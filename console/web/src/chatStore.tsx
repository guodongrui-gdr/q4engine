import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
  type SetStateAction,
} from 'react';
import { DEFAULT_CHAT_SETTINGS, type ChatSettings } from './chat';
import type { Turn } from './conversation';
import { useEngineState } from './live';

export interface ChatStoreState {
  turns: Turn[];
  system: string;
  toolInput: string;
  sampling: ChatSettings;
  input: string;
  runId: string | null;
}

export interface ChatStoreValue extends ChatStoreState {
  setTurns: (next: SetStateAction<Turn[]>) => void;
  setSystem: (next: SetStateAction<string>) => void;
  setToolInput: (next: SetStateAction<string>) => void;
  setSampling: (next: SetStateAction<ChatSettings>) => void;
  setInput: (next: SetStateAction<string>) => void;
  clearChat: () => void;
  resetOptions: () => void;
  resetAll: (runId?: string | null) => void;
}

export function initialChatState(runId: string | null = null): ChatStoreState {
  return {
    turns: [],
    system: '',
    toolInput: '',
    sampling: { ...DEFAULT_CHAT_SETTINGS },
    input: '',
    runId,
  };
}

// Clear conversation state only when switching to a different active engine run.
export function syncRunId(state: ChatStoreState, nextRunId: string | null): ChatStoreState {
  if (!nextRunId) return state;
  if (state.runId === null) return { ...state, runId: nextRunId };
  if (state.runId === nextRunId) return state;
  return initialChatState(nextRunId);
}

const ChatStoreContext = createContext<ChatStoreValue | null>(null);

function resolveAction<T>(next: SetStateAction<T>, prev: T): T {
  return typeof next === 'function' ? (next as (value: T) => T)(prev) : next;
}

// Keep Playground state in React memory only so messages survive tab switches
// within the current session without ever writing to browser storage.
export function ChatProvider({ children }: { children: ReactNode }) {
  const { run_id } = useEngineState();
  const [state, setState] = useState<ChatStoreState>(() => initialChatState(run_id));

  useEffect(() => {
    setState((prev) => syncRunId(prev, run_id));
  }, [run_id]);

  const setTurns = useCallback(
    (next: SetStateAction<Turn[]>) =>
      setState((prev) => ({ ...prev, turns: resolveAction(next, prev.turns) })),
    [],
  );
  const setSystem = useCallback(
    (next: SetStateAction<string>) =>
      setState((prev) => ({ ...prev, system: resolveAction(next, prev.system) })),
    [],
  );
  const setToolInput = useCallback(
    (next: SetStateAction<string>) =>
      setState((prev) => ({ ...prev, toolInput: resolveAction(next, prev.toolInput) })),
    [],
  );
  const setSampling = useCallback(
    (next: SetStateAction<ChatSettings>) =>
      setState((prev) => ({ ...prev, sampling: resolveAction(next, prev.sampling) })),
    [],
  );
  const setInput = useCallback(
    (next: SetStateAction<string>) =>
      setState((prev) => ({ ...prev, input: resolveAction(next, prev.input) })),
    [],
  );
  const clearChat = useCallback(() => setState((prev) => ({ ...prev, turns: [], input: '' })), []);
  const resetOptions = useCallback(
    () =>
      setState((prev) => ({
        ...prev,
        sampling: { ...DEFAULT_CHAT_SETTINGS },
        system: '',
        toolInput: '',
      })),
    [],
  );
  const resetAll = useCallback(
    (nextRunId?: string | null) =>
      setState((prev) => initialChatState(nextRunId === undefined ? prev.runId : nextRunId)),
    [],
  );

  const value = useMemo<ChatStoreValue>(
    () => ({
      ...state,
      setTurns,
      setSystem,
      setToolInput,
      setSampling,
      setInput,
      clearChat,
      resetOptions,
      resetAll,
    }),
    [state, setTurns, setSystem, setToolInput, setSampling, setInput, clearChat, resetOptions, resetAll],
  );

  return <ChatStoreContext.Provider value={value}>{children}</ChatStoreContext.Provider>;
}

export function useChatStore(): ChatStoreValue {
  const value = useContext(ChatStoreContext);
  if (!value) throw new Error('ChatProvider is required');
  return value;
}
