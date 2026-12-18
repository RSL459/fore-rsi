// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

// Bridge ForeRSI loopback `/inputs` prompts and `/turn` lifecycle events into Claude Code.

let endpoint;
let activeTurn;
let roleFile;
let roleInstructions;
let steeredTurn;
let completedTurn;
let workflowPrompt = false;
let modelTimer;

/** Connect workflow input and native turn events to this visible conversation. */
export function register(on) {
  on('session.start', async ($, e, next) => {
    const started = await next(e);
    roleFile = await $.env.get('FORERSI_ROLE_FILE');
    if (roleFile) {
      try { roleInstructions = await $.fs.read(roleFile); } catch { roleInstructions = undefined; }
    }
    const file = await $.env.get('FORERSI_MCP_ADDRESS_FILE');
    if (file) {
      try {
        endpoint = (await $.fs.read(file)).trim().replace(/\/mcp$/, '');
      } catch {
        endpoint = undefined;
      }
      if (endpoint) {
        await report($, { event: 'session', transcript: (await $.session.info()).transcriptPath });
        void readInputs($, file).catch(error => report($, { event: 'failed', error: String(error) }));
        if (typeof $.session.model === 'function' && typeof $.clock?.every === 'function') {
          modelTimer?.cancel();
          let reportedModel;
          let reporting = false;
          const publishModel = async () => {
            if (reporting) return;
            reporting = true;
            try {
              const model = await $.session.model();
              if (model && model !== reportedModel) {
                await report($, { event: 'model', model });
                reportedModel = model;
              }
            } catch {
              // A pane can outlive its workflow host.
            } finally {
              reporting = false;
            }
          };
          modelTimer = $.clock.every(1000, publishModel);
          void publishModel();
        }
      }
    }
    return started;
  });
  on('session.end', ($, e, next) => {
    modelTimer?.cancel();
    modelTimer = undefined;
    return next(e);
  });
  // Add the member's role alongside the launcher's own instructions, including on native forks.
  on('prompt.compose', async ($, e, next) => {
    const result = await next(e);
    if (roleFile) {
      try { roleInstructions = await $.fs.read(roleFile); } catch {}
    }
    if (!roleInstructions) return result;
    return { sections: [...result.sections, { id: 'forersi-turn-events:role', scope: 'session', text: roleInstructions }] };
  });
  // The engine commits the prompt before starting its turn. Use its stamped
  // origin: a person can submit identical text, and another mod can rewrite it.
  on('session.append', { door: 'prompt' }, ($, e, next) => {
    if (!e.agentId && e.origin.kind === 'plugin' && e.origin.name === $.plugin.name) workflowPrompt = true;
    return next(e);
  });
  on('turn.start', async ($, e, next) => {
    if (!e.agentId) {
      activeTurn = { id: e.turnId, workflow: workflowPrompt };
      workflowPrompt = false;
      await report($, { event: 'start', turnId: e.turnId, workflow: activeTurn.workflow });
    } else {
      await report($, { event: 'subagent_start', agentId: String(e.agentId), turnId: String(e.turnId || '') });
    }
    return next(e);
  });
  // A workflow turn cannot answer permission prompts on behalf of the operator.
  on('classic.PermissionRequest', ($, e, next) => activeTurn?.workflow
    ? { decision: { behavior: 'deny', message: 'Operator approval is required for this action.' } }
    : next(e));
  on('classic.Elicitation', ($, e, next) => activeTurn?.workflow
    ? { block: 'No operator is available to answer this request.' } : next(e));
  on('turn.complete', async ($, e, next) => {
    if (!e.agentId) {
      if (activeTurn?.id === e.turnId) activeTurn = undefined;
      const reason = completedTurn === e.turnId && e.isAborted
        ? 'completed_step'
        : (steeredTurn === e.turnId && e.isAborted ? 'steered' : e.reason);
      if (completedTurn === e.turnId) completedTurn = undefined;
      if (steeredTurn === e.turnId) steeredTurn = undefined;
      await report($, { event: 'complete', turnId: e.turnId, reason });
    } else {
      await report($, { event: 'subagent_complete', agentId: String(e.agentId), turnId: String(e.turnId || '') });
    }
    return next(e);
  });
}

// The pipe blocks until the workflow has input. Its process belongs to the
// native mod and is reaped by Claude Code when the session or mod closes.
async function readInputs($, addressFile) {
  const python = await $.env.get('FORERSI_PYTHON');
  const bridge = `${$.plugin.root}/hooks/input_stream.py`;
  let buffer = '';
  for await (const chunk of $.process.spawn({ argv: [python, '-I', '-S', bridge, addressFile] })) {
    if (chunk.stream !== 'stdout') continue;
    buffer += chunk.text;
    const lines = buffer.split('\n');
    buffer = lines.pop();
    for (const line of lines) {
      if (!line.trim()) continue;
      const { mode, text } = JSON.parse(line);
      try {
        const turn = activeTurn?.id;
        if (mode === 'complete_step') {
          if (turn && activeTurn?.workflow) {
            completedTurn = turn;
            try { await $.turn.abort({ turnId: turn }); }
            catch { completedTurn = undefined; }
          }
          continue;
        }
        if (mode === 'steer' && turn) {
          steeredTurn = turn;
          try { await $.turn.abort({ turnId: turn }); }
          catch (error) {
            steeredTurn = undefined;
            if (activeTurn?.id === turn) throw error;
          }
        }
        const result = await $.prompt.submit({ text, asUser: true });
        if (result.drop) await report($, { event: 'failed', error: result.drop });
      } catch (error) {
        await report($, { event: 'failed', error: String(error) });
      }
    }
  }
}

async function report($, event) {
  if (!endpoint) return;
  const response = await $.http.fetch(`${endpoint}/turn`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_id: await $.session.id(), ...event }),
  });
  if (response.status !== 200) throw new Error(`ForeRSI turn endpoint returned HTTP ${response.status}`);
}
