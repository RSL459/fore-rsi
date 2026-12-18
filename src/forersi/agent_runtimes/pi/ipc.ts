// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

// Expose the interactive Pi session's state and message delivery through local IPC.
import { chmodSync, existsSync, readFileSync, rmSync } from "node:fs";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { dirname } from "node:path";
import {
  DEFAULT_COMPACTION_SETTINGS,
  getAgentDir,
  ProjectTrustStore,
  SettingsManager,
  type ExtensionAPI,
  type ExtensionContext,
} from "@earendil-works/pi-coding-agent";
import { applyContextWindow } from "./context_window.ts";

type MessageDeliveryMode = "queue" | "steer";

type MessageRequest = {
  message: string;
  mode: MessageDeliveryMode;
};

/** Serve state and message control for one Pi session. */
export default function serveIpc(pi: ExtensionAPI): void {
  const socketFlag = "forersi-ipc-socket";
  const portFlag = "forersi-ipc-port";
  const tokenFileFlag = "forersi-ipc-token-file";
  const windowFlag = "forersi-context-window";
  const compactPercentFlag = "forersi-auto-compact-percent";
  pi.registerFlag(socketFlag, { type: "string", description: "Private IPC socket for this workflow member" });
  pi.registerFlag(portFlag, { type: "string", description: "Private IPC port for this workflow member" });
  pi.registerFlag(tokenFileFlag, { type: "string", description: "File containing this member's private IPC token" });
  pi.registerFlag(windowFlag, { type: "string", description: "Workflow context window target in tokens" });
  pi.registerFlag(compactPercentFlag, { type: "string", description: "Workflow compaction threshold as a percentage" });

  const selectWindow = (_event: unknown, context: ExtensionContext) => applyContextWindow(pi, context, pi.getFlag(windowFlag));
  pi.on("session_start", selectWindow);
  pi.on("model_select", selectWindow);
  // A session opened before login can acquire its model only when its first turn starts.
  pi.on("before_agent_start", selectWindow);

  // Keep only numeric subscription windows. Other headers may contain credentials.
  pi.on("after_provider_response", ({ headers }, context) => {
    const provider = context.model?.provider;
    if (!provider || !/^[a-zA-Z0-9_.-]+$/.test(provider)) return;
    const counters: Record<string, { remaining: number; resets_at?: number }> = {};
    for (const unit of ["requests", "tokens", "input-tokens", "output-tokens"]) {
      for (const [remainingKey, resetKey] of [
        ["anthropic-ratelimit-" + unit + "-remaining", "anthropic-ratelimit-" + unit + "-reset"],
        ["x-ratelimit-remaining-" + unit, "x-ratelimit-reset-" + unit],
      ]) {
        const raw = headers[remainingKey]?.trim();
        if (!raw || !/^[0-9]+$/.test(raw) || !Number.isSafeInteger(Number(raw))) continue;
        counters[unit] = { remaining: Number(raw), resets_at: rateResetTime(headers[resetKey]) };
        break;
      }
    }
    if (Object.keys(counters).length) {
      const model = context.model?.id.replace(/[^A-Za-z0-9_.-]+/g, "-");
      pi.appendEntry("forersi-rate-limits", { provider, model, counters });
    }
    if (provider !== "openai-codex") return;
    const limits: Record<string, object> = {};
    for (const key of ["primary", "secondary"]) {
      const prefix = "x-codex-" + key + "-";
      const rawUsed = headers[prefix + "used-percent"]?.trim();
      const minutes = Number(headers[prefix + "window-minutes"]);
      const reset = headers[prefix + "reset-at"];
      if (!rawUsed || !Number.isInteger(minutes) || minutes <= 0) continue;
      const used = Number(rawUsed);
      if (!Number.isFinite(used) || used < 0 || used > 100) continue;
      if (reset !== undefined && (!Number.isSafeInteger(Number(reset)) || Number(reset) <= 0)) continue;
      limits[key] = { used_percent: used, window_minutes: minutes, resets_at: reset === undefined ? null : Number(reset) };
    }
    if (Object.keys(limits).length) pi.appendEntry("forersi-quota", { limit_id: "openai-codex", ...limits });
  });

  let lastCompactionAttempt: string | null | undefined;
  let server: Server | undefined;
  let socketPath: string | undefined;
  let settledSequence = 0;
  let settling = false;
  let aborted = false;
  let completedStepAbort = false;
  let lastRunError: string | undefined;
  let settledError: string | undefined;
  let inputRequired: string | undefined;
  const inFlightTools = new Set<string>();
  const settledWaiters = new Map<ServerResponse, number>();

  // The interactive entry uses Pi's own prompt. Members without an operator skip
  // undecided project resources without recording a decision in the user's profile.
  pi.on("project_trust", ({ cwd }) => {
    if (process.env.FORERSI_PI_INTERACTIVE_ENTRY === "1") return { trusted: "undecided" };
    const agentDir = getAgentDir();
    if (new ProjectTrustStore(agentDir).get(cwd) !== null ||
        SettingsManager.create(cwd, agentDir, { projectTrusted: false }).getDefaultProjectTrust() !== "ask") {
      return { trusted: "undecided" };
    }
    return { trusted: "no" };
  });

  // Headers acknowledge a running turn. Long experiments have no execution deadline;
  // only a settled turn or a blocking native dialog completes the wait.
  function acknowledgeStart(response: ServerResponse): void {
    if (!response.headersSent) {
      response.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
      response.flushHeaders();
    }
  }

  function finishWait(response: ServerResponse, problem?: string): void {
    acknowledgeStart(response);
    response.end(
      JSON.stringify(
        problem === undefined
          ? { settled_seq: settledSequence, aborted, ...(settledError ? { error: settledError } : {}) }
          : { input_required: problem },
      ),
    );
  }

  function notifyWaiters(problem?: string): void {
    for (const [response, after] of settledWaiters) {
      if (problem === undefined && settledSequence <= after) continue;
      finishWait(response, problem);
      settledWaiters.delete(response);
    }
  }

  pi.on("agent_start", () => {
    lastRunError = undefined;
    completedStepAbort = false;
    inFlightTools.clear();
    for (const response of settledWaiters.keys()) acknowledgeStart(response);
  });
  pi.on("tool_execution_start", ({ toolCallId }) => { inFlightTools.add(toolCallId); });
  pi.on("tool_execution_end", ({ toolCallId }) => { inFlightTools.delete(toolCallId); });
  pi.on("message_end", ({ message }) => {
    if (message.role === "assistant") {
      lastRunError = message.stopReason === "error"
        ? (message.errorMessage || "Pi assistant request failed.")
        : undefined;
    }
  });
  pi.on("session_before_compact", (_event, context) => {
    // Do not retry a native attempt against the same context, even if it failed or was cancelled.
    lastCompactionAttempt = context.sessionManager.getLeafId();
  });
  pi.on("agent_settled", async (event, context) => {
    const wasCompletedStep = completedStepAbort;
    completedStepAbort = false;
    inFlightTools.clear();
    settling = true;
    try {
      const percent = pi.getFlag(compactPercentFlag);
      // Wait before publishing settlement so workflow prompts do not race Pi's compaction.
      if ((!event.aborted || wasCompletedStep) && !lastRunError && typeof percent === "string" && lastCompactionAttempt !== context.sessionManager.getLeafId()) {
        await compactAtTarget(pi, context, Number(percent));
      }
    } finally {
      settledSequence++;
      settling = false;
      aborted = event.aborted && !wasCompletedStep;
      settledError = lastRunError;
      notifyWaiters();
    }
  });
  pi.on("ui_prompt_start", ({ kind, title }) => {
    inputRequired = `Pi requires terminal input (${kind}${title ? `: ${title}` : ""}).`;
    notifyWaiters(inputRequired);
  });
  pi.on("ui_prompt_end", () => { inputRequired = undefined; });

  pi.on("session_start", async (_event, context) => {
    if (context.mode !== "tui" && context.mode !== "rpc") return;
    const configuredSocket = pi.getFlag(socketFlag);
    const configuredPort = pi.getFlag(portFlag);
    const configuredTokenFile = pi.getFlag(tokenFileFlag);
    const port = typeof configuredPort === "string" ? Number.parseInt(configuredPort, 10) : undefined;
    if (
      typeof configuredTokenFile !== "string" ||
      (typeof configuredSocket !== "string" && !Number.isInteger(port))
    ) return;
    const configuredToken = readIpcToken(configuredTokenFile);
    if (!configuredToken) return;
    if (typeof configuredSocket === "string" && !existsSync(dirname(configuredSocket))) return;

    if (server) {
      const prior = server;
      server = undefined;
      await new Promise<void>(resolve => prior.close(() => resolve()));
    }
    if (typeof configuredSocket === "string") {
      rmSync(configuredSocket, { force: true });
      socketPath = configuredSocket;
    }
    const handleRequest = async (request: IncomingMessage, response: ServerResponse): Promise<void> => {
      if (request.headers.authorization !== `Bearer ${configuredToken}`) {
        response.writeHead(403).end();
        return;
      }
      if (request.method === "GET" && request.url === "/state") {
        sendJson(response, 200, {
          record_file: context.sessionManager.getSessionFile(), session_id: context.sessionManager.getSessionId(),
        });
        return;
      }
      if (
        request.method === "GET" &&
        (request.url === "/settled" || request.url?.startsWith("/settled?"))
      ) {
        try {
          const after = Number(new URL(request.url, "http://pi").searchParams.get("after") ?? NaN);
          if (!Number.isSafeInteger(after) || after < 0 || after > settledSequence + Number(settling)) {
            throw new Error("Invalid settle sequence for this session.");
          }
          if (settledSequence > after) {
            finishWait(response);
          } else if (inputRequired !== undefined) {
            finishWait(response, inputRequired);
          } else {
            settledWaiters.set(response, after);
            response.once("close", () => settledWaiters.delete(response));
            if (!context.isIdle()) acknowledgeStart(response);
          }
        } catch (error) {
          sendJson(response, 400, { error: String(error) });
        }
        return;
      }
      if (request.method === "POST" && request.url === "/complete-step") {
        if (!context.isIdle() && !settling && inFlightTools.size === 0) {
          completedStepAbort = true;
          context.abort();
          sendJson(response, 200, { aborted_in_place: true });
        } else {
          sendJson(response, 200, { aborted_in_place: false, active_tools: inFlightTools.size });
        }
        return;
      }
      if (request.method === "POST" && request.url === "/message") {
        try {
          const { message, mode } = await readMessageRequest(request);
          if (inputRequired !== undefined) {
            sendJson(response, 409, { error: inputRequired });
            return;
          }
          // Pi defers messages sent from the settled boundary to a new run.
          const after = settledSequence + Number(settling);
          pi.sendUserMessage(message, { deliverAs: mode === "queue" ? "followUp" : "steer" });
          sendJson(response, 202, { after });
        } catch (error) {
          sendJson(response, 400, { error: String(error) });
        }
        return;
      }
      response.writeHead(404).end();
    };
    const listener = createServer((request, response) => {
      void handleRequest(request, response).catch((error: unknown) => {
        if (response.headersSent) response.destroy();
        else sendJson(response, 500, { error: String(error) });
      });
    });
    server = listener;
    await new Promise<void>((resolve, reject) => {
      listener.once("error", reject);
      const listening = () => { listener.off("error", reject); resolve(); };
      if (typeof configuredSocket === "string") listener.listen(configuredSocket, listening);
      else listener.listen({ host: "127.0.0.1", port: port ?? 0 }, listening);
    });
    if (typeof configuredSocket === "string") chmodSync(configuredSocket, 0o600);
  });

  pi.on("session_shutdown", () => {
    for (const response of settledWaiters.keys()) response.destroy();
    settledWaiters.clear();
    if (!server) return;
    server.close();
    server = undefined;
    if (socketPath) {
      rmSync(socketPath, { force: true });
      socketPath = undefined;
    }
  });
}

function rateResetTime(raw?: string): number | undefined {
  if (!raw) return undefined;
  const value = raw.trim();
  if (/^\d{10}(?:\d{3})?$/.test(value)) {
    return value.length === 10 ? Number(value) : Math.ceil(Number(value) / 1000);
  }
  if (/^\d{4}-\d\d-\d\dT.*(?:Z|[+-]\d\d:\d\d)$/.test(value)) {
    const date = Date.parse(value);
    return Number.isFinite(date) ? Math.ceil(date / 1000) : undefined;
  }
  if (!/^(?:\d+(?:\.\d+)?(?:ms|s|m|h|d))+$/.test(value)) return undefined;
  const scale: Record<string, number> = { ms: 1, s: 1000, m: 60000, h: 3600000, d: 86400000 };
  let delay = 0;
  for (const part of value.matchAll(/(\d+(?:\.\d+)?)(ms|s|m|h|d)/g)) {
    delay += Number(part[1]) * scale[part[2]];
  }
  return Math.ceil((Date.now() + delay) / 1000);
}

async function readMessageRequest(request: IncomingMessage): Promise<MessageRequest> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
  }
  const value = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Partial<MessageRequest>;
  if (
    typeof value.message !== "string" ||
    value.message.length === 0 ||
    (value.mode !== "queue" && value.mode !== "steer")
  ) {
    throw new Error("message requests require non-empty message and queue or steer mode");
  }
  return { message: value.message, mode: value.mode };
}

function readIpcToken(tokenFile: string): string | undefined {
  try {
    const token = readFileSync(tokenFile, "utf8").trim();
    return token.length > 0 ? token : undefined;
  } catch (error) {
    // A native pane reopened after its workflow stopped has no live IPC token file.
    if (error && typeof error === "object" && "code" in error && error.code === "ENOENT") {
      return undefined;
    }
    throw error;
  }
}

function sendJson(response: ServerResponse, status: number, value: object): void {
  response.writeHead(status, { "Content-Type": "application/json; charset=utf-8" });
  response.end(JSON.stringify(value));
}

/** Ask Pi to summarize at the workflow budget while the session is idle. */
async function compactAtTarget(
  pi: ExtensionAPI, context: ExtensionContext, percent: number,
): Promise<void> {
  if (!context.isIdle()) return;
  const settings = pi.getSettings().compaction;
  const model = context.model;
  if (!(settings?.enabled ?? DEFAULT_COMPACTION_SETTINGS.enabled) ||
      settings?.reserveTokens !== undefined ||
      (model && settings?.modelOverrides?.[`${model.provider}/${model.id}`]?.reserveTokens !== undefined)) return;

  const usage = context.getContextUsage();
  if (usage?.tokens == null) return;
  const target = usage.contextWindow * percent / 100;
  // Above Pi's own threshold, let its native path own compaction, including failed attempts.
  if (!(usage.tokens >= target) || usage.tokens > usage.contextWindow - DEFAULT_COMPACTION_SETTINGS.reserveTokens) return;

  // Pi presents the outcome itself. A failed or cancelled summary does not fail the completed turn.
  await new Promise<void>(resolve => context.compact({ onComplete: () => resolve(), onError: () => resolve() }));
}
