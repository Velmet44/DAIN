/** localStorage persistence for conversations + client settings.
 *
 * Versioned keys so a future shape change can migrate instead of silently
 * dropping a user's chat history. Older unversioned keys (dain:base_url,
 * dain:api_key, dain:model) are migrated on first load, then left alone. */

import type { ClientSettings, Conversation } from "./types";
import { defaultMaxTokens } from "./api";
import { logInfo, logWarn } from "./logs";

const CHATS_KEY = "dain:chats:v1";
const SETTINGS_KEY = "dain:settings:v2";
const LEGACY_SETTINGS_KEY = "dain:settings:v1";
const META_SNAPSHOT_KEY = "dain:meta:v1";

export interface CoordinatorMeta {
  url?: string;
  apiKey?: string;
  modelId?: string;
}

const MAX_CHATS = 50;
const MAX_MESSAGES_PER_CHAT = 200;

// Demo posture: no system preamble. The node runs a small base model on CPU,
// where every prompt token costs prefill time, and the public coordinator has a
// 30 s response cap. A bare `User: ... / Assistant:` transcript keeps the first
// token inside that window. Users can still add a prompt in Settings.
export const DEFAULT_SYSTEM_PROMPT = "";

export function defaultSettings(url: string, apiKey: string, model: string): ClientSettings {
  return {
    url: url || "http://127.0.0.1:8000",
    apiKey,
    modelId: model,
    maxTokens: defaultMaxTokens(),
    systemPrompt: DEFAULT_SYSTEM_PROMPT,
    sendHistory: true,
  };
}

function readJson<T>(key: string): T | null {
  try {
    const raw = localStorage.getItem(key);
    return raw ? (JSON.parse(raw) as T) : null;
  } catch {
    logWarn(`${key}: unreadable, resetting`);
    return null;
  }
}

function mergeStored(
  settings: ClientSettings,
  stored: Partial<ClientSettings>,
  envUrl: string,
  envKey: string,
): void {
  for (const key of Object.keys(settings) as (keyof ClientSettings)[]) {
    const value = stored[key];
    if (value !== undefined && value !== null && `${value}` !== "") {
      // The launcher bakes env defaults into the bundle: a fresh page load
      // must honor them over a stale stored URL/key from a previous run.
      if (key === "url" && envUrl && value !== envUrl) {
        logInfo("settings: env-provided URL wins over stored value");
        continue;
      }
      if (key === "apiKey" && envKey && value !== envKey) {
        logInfo("settings: env-provided API key wins over stored value");
        continue;
      }
      (settings[key] as unknown) = value;
    }
  }
}

export function loadSettings(
  url: string,
  apiKey: string,
  model: string,
): ClientSettings {
  const settings = { ...defaultSettings(url, apiKey, model) };
  const stored = readJson<Partial<ClientSettings>>(SETTINGS_KEY);
  if (stored) {
    mergeStored(settings, stored, url, apiKey);
    settings.maxTokens = Math.max(1, Math.min(128, Math.floor(Number(settings.maxTokens) || 24)));
    return settings;
  }
  // v1 -> v2: keep the connection identity, but let the new demo defaults
  // (no system prompt, 24 max tokens) replace the old long preamble and
  // 64-token reply budget already stored on devices.
  const v1 = readJson<Partial<ClientSettings>>(LEGACY_SETTINGS_KEY);
  if (v1) {
    mergeStored(
      settings,
      {
        url: v1.url,
        apiKey: v1.apiKey,
        modelId: v1.modelId,
        sendHistory: v1.sendHistory,
      },
      url,
      apiKey,
    );
    saveSettings(settings);
    logInfo("settings: migrated v1 -> v2 (short demo prompt)");
    return settings;
  }
  // First run on the pre-v1 schema: adopt user-edited values from the
  // pre-sidebar client (JSON-encoded [value, userEdited] pairs) so an upgrade
  // never loses the configured coordinator URL/key/model.
  for (const [key, legacy] of [
    ["url", "dain:base_url"],
    ["apiKey", "dain:api_key"],
    ["modelId", "dain:model"],
  ] as const) {
    try {
      const raw = localStorage.getItem(legacy);
      if (!raw) continue;
      const parsed = JSON.parse(raw) as [string, boolean];
      if (Array.isArray(parsed) && parsed[1] && typeof parsed[0] === "string" && parsed[0]) {
        logInfo(`settings: migrated ${legacy}`);
        (settings[key] as unknown) = parsed[0];
      }
    } catch {
      /* legacy value unreadable — ignore */
    }
  }
  settings.maxTokens = Math.max(1, Math.min(128, Math.floor(Number(settings.maxTokens) || 24)));
  return settings;
}

/**
 * S23 meta-bootstrap: merge the published coordinator metadata (fetched at
 * app open) into the settings. A field only follows the meta document while
 * it is "untouched" — i.e. it still equals the last meta value we applied.
 * Once the user edits it in the Settings modal it diverges from the snapshot
 * and meta stops overriding it (until they save a value equal to meta again).
 * This is what lets the operator rotate the client API key or migrate the
 * coordinator to a new machine by re-publishing one JSON file.
 */
export function applyMeta(
  settings: ClientSettings,
  meta: CoordinatorMeta | null,
): ClientSettings {
  if (!meta) return settings;
  const snapshot = readJson<Partial<ClientSettings>>(META_SNAPSHOT_KEY) ?? {};
  const out: ClientSettings = { ...settings };
  const fields: (keyof ClientSettings)[] = ["url", "apiKey", "modelId"];
  const metaMap: Record<string, string | undefined> = {
    url: meta.url,
    apiKey: meta.apiKey,
    modelId: meta.modelId,
  };
  let touched = false;
  for (const field of fields) {
    const metaValue = metaMap[field];
    if (!metaValue) continue;
    const untouched =
      snapshot[field] === undefined || snapshot[field] === null || out[field] === snapshot[field];
    if (untouched && out[field] !== metaValue) {
      (out[field] as string) = metaValue;
      touched = true;
      logInfo(`meta: ${field} -> ${field === "apiKey" ? "(set)" : metaValue}`);
    }
  }
  try {
    localStorage.setItem(
      META_SNAPSHOT_KEY,
      JSON.stringify({ url: out.url, apiKey: out.apiKey, modelId: out.modelId }),
    );
  } catch {
    /* storage unavailable */
  }
  return touched ? out : settings;
}

export function saveSettings(settings: ClientSettings): void {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    /* storage unavailable (private mode) */
  }
}

function sanitizeConversation(conv: Partial<Conversation>): Conversation | null {
  if (!conv || typeof conv.id !== "string" || !Array.isArray(conv.messages)) {
    return null;
  }
  const messages = conv.messages
    .filter((m) => m && typeof m.content === "string" && (m.role === "user" || m.role === "assistant"))
    .map((m, i) => ({
      id: typeof m.id === "string" ? m.id : `${conv.id}-${i}`,
      role: m.role,
      content: m.content,
      ts: typeof m.ts === "number" ? m.ts : Date.now(),
      ...(m.stats ? { stats: m.stats } : {}),
    }));
  return {
    id: conv.id,
    title: typeof conv.title === "string" && conv.title ? conv.title : "Untitled chat",
    createdAt: typeof conv.createdAt === "number" ? conv.createdAt : Date.now(),
    updatedAt: typeof conv.updatedAt === "number" ? conv.updatedAt : Date.now(),
    messages: messages.slice(-MAX_MESSAGES_PER_CHAT),
  };
}

export function loadConversations(): Conversation[] {
  const stored = readJson<Partial<Conversation>[]>(CHATS_KEY);
  if (!stored) return [];
  return stored
    .map(sanitizeConversation)
    .filter((c): c is Conversation => c !== null)
    .sort((a, b) => b.updatedAt - a.updatedAt)
    .slice(0, MAX_CHATS);
}

export function saveConversations(conversations: Conversation[]): void {
  try {
    localStorage.setItem(
      CHATS_KEY,
      JSON.stringify(conversations.slice(0, MAX_CHATS)),
    );
  } catch (e) {
    // Quota exceeded: drop the oldest half and retry once so a long session
    // never loses the *current* chat.
    if (conversations.length > 4) {
      logWarn("storage quota exceeded, pruning oldest chats");
      try {
        localStorage.setItem(
          CHATS_KEY,
          JSON.stringify(conversations.slice(0, Math.ceil(conversations.length / 2))),
        );
      } catch {
        /* give up quietly */
      }
    }
  }
}

export function newConversation(): Conversation {
  const now = Date.now();
  return {
    id: `c-${now.toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
    title: "New chat",
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

export function titleFromMessage(text: string): string {
  const clean = text.replace(/\s+/g, " ").trim();
  if (!clean) return "New chat";
  return clean.length > 42 ? `${clean.slice(0, 42)}…` : clean;
}

export function relativeTime(ts: number): string {
  const secs = Math.floor((Date.now() - ts) / 1000);
  if (secs < 60) return "just now";
  const mins = Math.floor(secs / 60);
  if (mins < 60) return `${mins}m ago`;
  const hours = Math.floor(mins / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.floor(hours / 24);
  return `${days}d ago`;
}
