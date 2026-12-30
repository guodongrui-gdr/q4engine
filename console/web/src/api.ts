import { QueryClient } from '@tanstack/react-query';
import { chatFailure } from './chat';
import i18n from './i18n';

export const queries = new QueryClient({
  defaultOptions: {
    queries: { retry: false, refetchOnWindowFocus: false, staleTime: 10_000 },
    mutations: { retry: false, gcTime: 0 },
  },
});

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

export function endSession(expired = false) {
  // Keep the mounted session observer attached while removing private data.
  void queries.cancelQueries({ queryKey: ['session'] });
  queries.removeQueries({ predicate: (q) => q.queryKey[0] !== 'session' });
  queries.getMutationCache().clear();
  queries.setQueryData(
    ['session'],
    expired ? { authenticated: false, expired: true } : { authenticated: false },
  );
}

export async function request(path: string, body?: unknown, signal?: AbortSignal): Promise<Response> {
  let response: Response;
  try {
    response = await fetch('/api/' + path, {
      credentials: 'same-origin',
      mode: 'same-origin',
      cache: 'no-store',
      redirect: 'error',
      signal,
      ...(body !== undefined
        ? {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
          }
        : {}),
    });
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new ApiError(0, i18n.t('networkError'));
  }
  if (!response.ok) {
    if (response.status === 401 && path !== 'login' && path !== 'session') endSession(true);
    const payload = await response.json().catch(() => null);
    // Never relay arbitrary completion errors or an upstream HTML error body.
    const message =
      path === 'chat'
        ? chatFailure(payload?.detail, response.status)
        : typeof payload?.detail === 'string'
          ? payload.detail
          : i18n.t('requestError');
    throw new ApiError(response.status, message);
  }
  return response;
}

export async function api<T>(path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  const response = await request(path, body, signal);
  if (response.status === 204) return undefined as T;
  return response.json();
}

export function query(params: Record<string, string | number | null | undefined>): string {
  const q = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== null && value !== undefined && value !== '') q.set(key, String(value));
  }
  return q.toString();
}

export function errorText(error: unknown): string {
  return error instanceof ApiError ? error.message : i18n.t('requestError');
}
