import { create } from 'zustand';
import { fetchMe, login as apiLogin, logout as apiLogout } from '@/api/auth';
import type { Role, SessionUser } from '@/api/auth';
import { setUnauthorizedHandler } from '@/api/client';

const RANK: Record<Role, number> = { read: 0, write: 1, admin: 2 };

interface AuthState {
    // False until the first /api/auth/me answer; the app waits for it before deciding
    // between the main view and the login screen.
    loaded: boolean;
    setupMode: boolean;
    user: SessionUser | null;
    anonymousRead: boolean;
    loginOpen: boolean;
    view: 'app' | 'admin';
    refresh: () => Promise<void>;
    login: (username: string, password: string) => Promise<void>;
    logout: () => Promise<void>;
    setUser: (user: SessionUser) => void;
    openLogin: (open: boolean) => void;
    setView: (view: 'app' | 'admin') => void;
}

export const useAuthStore = create<AuthState>((set) => ({
    loaded: false,
    setupMode: false,
    user: null,
    anonymousRead: true,
    loginOpen: false,
    view: 'app',
    refresh: async () => {
        try {
            const me = await fetchMe();
            set((s) => ({
                loaded: true,
                setupMode: me.setup_mode,
                user: me.user,
                anonymousRead: me.anonymous_read,
                // A demotion seen by the poll takes the admin page away with it.
                view: me.user?.role === 'admin' ? s.view : 'app',
            }));
        } catch {
            // Backend unreachable. Leave what is known alone; the next poll retries.
            set({ loaded: true });
        }
    },
    login: async (username, password) => {
        const { user } = await apiLogin(username, password);
        set({ user, loginOpen: false });
    },
    logout: async () => {
        try {
            await apiLogout();
        } finally {
            set({ user: null, view: 'app' });
        }
    },
    setUser: (user) => set({ user, loginOpen: false }),
    openLogin: (open) => set({ loginOpen: open }),
    setView: (view) => set({ view }),
}));

// Any API call answering 401 means the session is gone (expired, or the account was
// removed). Re-read who we are and offer the login form.
setUnauthorizedHandler(() => {
    const s = useAuthStore.getState();
    if (s.setupMode) return;
    void s.refresh();
    if (!s.loginOpen) s.openLogin(true);
});

function allows(s: AuthState, need: Role): boolean {
    // Setup mode: the server accepts everything, so the UI offers everything.
    if (s.setupMode) return need !== 'admin';
    return s.user !== null && RANK[s.user.role] >= RANK[need];
}

/** Whether the visitor may start, stop or change anything. */
export const useCanWrite = () => useAuthStore((s) => allows(s, 'write'));
export const useIsAdmin = () => useAuthStore((s) => allows(s, 'admin'));
/** Why an action is disabled, for a tooltip or title. Null when it is allowed. */
export const useWriteBlockedReason = () =>
    useAuthStore((s) => {
        if (allows(s, 'write')) return null;
        return s.user ? `Your role (${s.user.role}) is read-only` : 'Log in to do this';
    });
