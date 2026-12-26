/**
 * Capture policy & Agent-turn refinement for MoEMem Gateway (spec §2.3, §4.1).
 * Supports three policies: `all` | `chat_only` | `opt_in`, plus `refineAgentTurns`.
 */

export const CAPTURE_POLICIES = Object.freeze(['all', 'chat_only', 'opt_in']);

/** Extract plain text from an OpenAI message `content` (string or parts array). */
export function extractMessageText(content) {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  const parts = [];
  for (const part of content) {
    if (typeof part === 'string') parts.push(part);
    else if (part && typeof part === 'object' && part.type === 'text' && typeof part.text === 'string') {
      parts.push(part.text);
    }
  }
  return parts.join('\n');
}

/** Extract the last meaningful user message and detect tool/agent traffic in messages. */
export function extractLatestUserTurn(messages) {
  if (!Array.isArray(messages) || messages.length === 0) {
    return { userText: '', hasToolMessages: false };
  }
  let hasToolMessages = false;
  let userText = '';
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const msg = messages[i];
    if (!msg || typeof msg !== 'object') continue;
    if (msg.role === 'tool' || msg.role === 'function' || Array.isArray(msg.tool_calls)) {
      hasToolMessages = true;
    }
    if (!userText && msg.role === 'user') {
      const text = extractMessageText(msg.content).trim();
      if (text) userText = text;
    }
  }
  return { userText, hasToolMessages };
}

/** Heuristic check: does text look like a heavy code / tool dump rather than normal chat? */
export function isHeavyCodeOrToolTurn(text) {
  if (!text || typeof text !== 'string') return false;
  const trimmed = text.trim();
  if (!trimmed) return false;
  // Pure JSON object/array payload (common in tool outputs / structured agent prompts)
  if (trimmed.length > 200 && ((trimmed.startsWith('{') && trimmed.endsWith('}')) || (trimmed.startsWith('[') && trimmed.endsWith(']')))) {
    try {
      JSON.parse(trimmed);
      return true;
    } catch { /* not pure json */ }
  }
  // Ratio of fenced code blocks > 65% and substantial length
  const fences = trimmed.match(/```[\s\S]*?```/g) || [];
  const codeChars = fences.reduce((sum, block) => sum + block.length, 0);
  if (codeChars >= 600 && codeChars / trimmed.length >= 0.65) return true;
  // Long diff or terminal log dump
  const diffLines = (trimmed.match(/^(?:diff --git|@@ |[+-]{3} [ab]\/|\s+at\s+.+:\d+:\d+)/gm) || []).length;
  if (diffLines >= 8 && trimmed.length >= 500) return true;
  return false;
}

/**
 * Decide whether this turn should be captured into `pending_turns`.
 */
export function shouldCaptureTurn({
  capturePolicy = 'all',
  explicitRecord = undefined,
  captureEnabled = true,
  paused = false,
  incognito = false,
  isInternalTrainer = false,
  userText = '',
  assistantText = '',
  hasTools = false,
  hadAssistantToolCalls = false,
} = {}) {
  if (!captureEnabled || paused || incognito || isInternalTrainer) return false;
  if (explicitRecord === false) return false;
  const policy = CAPTURE_POLICIES.includes(capturePolicy) ? capturePolicy : 'all';
  if (policy === 'opt_in') {
    return explicitRecord === true;
  }
  if (policy === 'chat_only') {
    if (hadAssistantToolCalls && (!assistantText || assistantText.trim().length < 20)) return false;
    if (hasTools && isHeavyCodeOrToolTurn(userText)) return false;
    if (isHeavyCodeOrToolTurn(userText) && isHeavyCodeOrToolTurn(assistantText)) return false;
    if (isHeavyCodeOrToolTurn(assistantText) && !userText.trim()) return false;
  }
  return Boolean((userText && userText.trim()) || (assistantText && assistantText.trim()));
}

/**
 * Refine long Agent / code / tool-call content so only user intent & key
 * conclusions enter the memory queue (spec §2.3 `refineAgentTurns`).
 */
export function refineAgentText(text, { maxChars = 4000 } = {}) {
  if (typeof text !== 'string') return '';
  let out = text;

  // 1. Replace large fenced code blocks (>8 lines or >360 chars) with compact marker.
  out = out.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (full, lang, body) => {
    const lines = body.split('\n');
    if (lines.length <= 8 && body.length <= 360) return full;
    const label = lang ? `${lang} ` : '';
    return `[omitted ${label}code block (${lines.length} lines)]`;
  });

  // 2. Strip inline XML/JSON tool_call / tool_result wrappers if long.
  out = out.replace(/<(?:tool_call|tool_response|function_calls|invoke|system-reminder)>[\s\S]*?<\/(?:tool_call|tool_response|function_calls|invoke|system-reminder)>/gi, (m) => {
    return m.length > 240 ? '[omitted tool payload]' : m;
  });

  // 3. Collapse huge standalone JSON blobs (>400 chars).
  out = out.replace(/(?:^|\n)(\{[\s\S]{400,}?\})(?=\n|$)/g, (full, jsonCandidate) => {
    try {
      JSON.parse(jsonCandidate);
      return '\n[omitted JSON payload]';
    } catch {
      return full;
    }
  });

  // 4. Normalize excessive blank lines and trim.
  out = out.replace(/\n{3,}/g, '\n\n').trim();

  const limit = Math.max(100, Number(maxChars) || 4000);
  if (out.length > limit) {
    // Keep head (intent) and tail (conclusion) when truncating very long turns.
    const headLen = Math.floor(limit * 0.65);
    const tailLen = Math.max(0, limit - headLen - 16);
    out = `${out.slice(0, headLen).trim()}\n...[refined]...\n${out.slice(out.length - tailLen).trim()}`;
  }
  return out;
}

export function prepareCapturedTurn({ userText = '', assistantText = '', refineAgentTurns = true, maxChars = 4000 } = {}) {
  const cleanUser = refineAgentTurns
    ? refineAgentText(userText, { maxChars })
    : String(userText || '').trim().slice(0, maxChars);
  const cleanAssistant = refineAgentTurns
    ? refineAgentText(assistantText, { maxChars })
    : String(assistantText || '').trim().slice(0, maxChars);
  return { userText: cleanUser, assistantText: cleanAssistant };
}
