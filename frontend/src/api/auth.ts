import { apiFetch } from './client';

export type Role = 'read' | 'write' | 'admin';
export const ROLES: Role[] = ['read', 'write', 'admin'];

export interface SessionUser {
    username: string;
    role: Role;
}

export interface Me {
    // No account exists yet: the server is open and nobody can log in.
    setup_mode: boolean;
    user: SessionUser | null;
    anonymous_read: boolean;
}

export interface AdminUser {
    id: number;
    username: string;
    role: Role;
    created_at: string;
    last_login: string | null;
}

export interface Invite {
    id: number;
    kind: 'invite' | 'reset';
    role: Role | null; // null: the default role at the time the link is used
    for_user: string | null;
    created_by: string;
    created_at: string;
    expires_at: string;
    used_at: string | null;
    used_by: string | null;
}

// The token is returned once, when the link is created. The server keeps only a hash.
export type NewLink = Invite & { token: string };

export interface AuthSettings {
    default_role: Role;
    anonymous_read: boolean;
}

export interface LinkInfo {
    kind: 'invite' | 'reset';
    role: Role | null;
    username: string | null;
}

const json = (method: string, body?: unknown): RequestInit => ({
    method,
    body: body === undefined ? undefined : JSON.stringify(body),
});

export const fetchMe = () => apiFetch<Me>('/api/auth/me');
export const login = (username: string, password: string) =>
    apiFetch<{ user: SessionUser }>('/api/auth/login', json('POST', { username, password }));
export const logout = () => apiFetch<{ ok: boolean }>('/api/auth/logout', json('POST'));
export const changePassword = (current: string, next: string) =>
    apiFetch<{ ok: boolean }>('/api/auth/password', json('POST', { current, new: next }));
export const peekLink = (token: string) =>
    apiFetch<LinkInfo>(`/api/auth/link/${encodeURIComponent(token)}`);
export const redeemLink = (token: string, username: string, password: string) =>
    apiFetch<{ user: SessionUser }>(
        `/api/auth/link/${encodeURIComponent(token)}`,
        json('POST', { username, password }),
    );

export const fetchUsers = () => apiFetch<{ users: AdminUser[] }>('/api/admin/users');
export const setUserRole = (id: number, role: Role) =>
    apiFetch<{ user: AdminUser }>(`/api/admin/users/${id}`, json('PATCH', { role }));
export const deleteUser = (id: number) =>
    apiFetch<{ ok: boolean }>(`/api/admin/users/${id}`, json('DELETE'));
export const createResetLink = (id: number) =>
    apiFetch<NewLink>(`/api/admin/users/${id}/reset-link`, json('POST'));
export const fetchInvites = () => apiFetch<{ invites: Invite[] }>('/api/admin/invites');
export const createInvite = (role: Role | null, days: number) =>
    apiFetch<NewLink>('/api/admin/invites', json('POST', { role, days }));
export const revokeInvite = (id: number) =>
    apiFetch<{ ok: boolean }>(`/api/admin/invites/${id}`, json('DELETE'));
export const fetchSettings = () => apiFetch<AuthSettings>('/api/admin/settings');
export const updateSettings = (patch: Partial<AuthSettings>) =>
    apiFetch<AuthSettings>('/api/admin/settings', json('PUT', patch));

/** The address a person opens to redeem a link. The token rides in the query string
 * because the app has no router: the server only ever serves index.html at its base path. */
export function linkUrl(token: string): string {
    // BASE_URL is "/" unless the app is built to live under a path (VITE_BASE_PATH).
    return `${window.location.origin}${import.meta.env.BASE_URL}?link=${encodeURIComponent(token)}`;
}
