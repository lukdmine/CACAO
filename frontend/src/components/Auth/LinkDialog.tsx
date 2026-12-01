import { useEffect, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { peekLink, redeemLink } from '@/api/auth';
import type { LinkInfo } from '@/api/auth';
import { errorMessage } from '@/api/client';
import { useAuthStore } from '@/store/authStore';
import { Loader2 } from 'lucide-react';
import { toast } from 'sonner';
import { RoleBadge } from './roles';

function tokenFromUrl(): string | null {
    return new URLSearchParams(window.location.search).get('link');
}

function clearTokenFromUrl() {
    const url = new URL(window.location.href);
    url.searchParams.delete('link');
    window.history.replaceState(null, '', url.pathname + url.search + url.hash);
}

/** Opens by itself when the page was reached through an invite or reset link. */
export function LinkDialog() {
    const setUser = useAuthStore((s) => s.setUser);
    const [token] = useState(tokenFromUrl);
    const [open, setOpen] = useState(token !== null);
    const [info, setInfo] = useState<LinkInfo | null>(null);
    const [dead, setDead] = useState(false);
    const [username, setUsername] = useState('');
    const [password, setPassword] = useState('');
    const [repeat, setRepeat] = useState('');
    const [error, setError] = useState<string | null>(null);
    const [busy, setBusy] = useState(false);

    useEffect(() => {
        if (!token) return;
        peekLink(token).then(setInfo, () => setDead(true));
    }, [token]);

    const close = (next: boolean) => {
        setOpen(next);
        if (!next) clearTokenFromUrl();
    };

    const isReset = info?.kind === 'reset';
    const mismatch = repeat.length > 0 && repeat !== password;
    const ready = password.length >= 8 && repeat === password && (isReset || username.trim().length >= 3);

    const submit = async (e: React.FormEvent) => {
        e.preventDefault();
        if (!token) return;
        setBusy(true);
        setError(null);
        try {
            const { user } = await redeemLink(token, username.trim(), password);
            setUser(user);
            toast.success(isReset ? 'Password changed' : `Welcome, ${user.username}`);
            close(false);
        } catch (err) {
            setError(errorMessage(err, 'Could not reach the server'));
        } finally {
            setBusy(false);
        }
    };

    if (!token) return null;
    return (
        <Dialog open={open} onOpenChange={close}>
            <DialogContent className="sm:max-w-sm">
                {dead ? (
                    <DialogHeader>
                        <DialogTitle>This link is not valid</DialogTitle>
                        <DialogDescription>
                            It was already used, it expired, or it was revoked. Ask an admin for a new one.
                        </DialogDescription>
                    </DialogHeader>
                ) : !info ? (
                    <div className="flex items-center justify-center py-8 text-muted-foreground">
                        <Loader2 className="animate-spin" />
                    </div>
                ) : (
                    <>
                        <DialogHeader>
                            <DialogTitle>{isReset ? 'Choose a new password' : 'Create your account'}</DialogTitle>
                            <DialogDescription asChild>
                                <div className="flex items-center gap-2">
                                    {isReset ? (
                                        <span>
                                            For the account <span className="font-medium text-foreground">{info.username}</span>.
                                            Other sessions of it will be logged out.
                                        </span>
                                    ) : (
                                        <>
                                            <span>You were invited with the role</span>
                                            {info.role && <RoleBadge role={info.role} />}
                                        </>
                                    )}
                                </div>
                            </DialogDescription>
                        </DialogHeader>
                        <form onSubmit={submit} className="space-y-4">
                            {!isReset && (
                                <div className="space-y-1.5">
                                    <Label htmlFor="link-username">Username</Label>
                                    <Input
                                        id="link-username"
                                        autoFocus
                                        autoComplete="username"
                                        value={username}
                                        onChange={(e) => setUsername(e.target.value)}
                                    />
                                    <p className="text-xs text-muted-foreground">3 to 32 letters, digits, dots, dashes or underscores.</p>
                                </div>
                            )}
                            <div className="space-y-1.5">
                                <Label htmlFor="link-password">Password</Label>
                                <Input
                                    id="link-password"
                                    type="password"
                                    autoFocus={isReset}
                                    autoComplete="new-password"
                                    value={password}
                                    onChange={(e) => setPassword(e.target.value)}
                                />
                                <p className="text-xs text-muted-foreground">At least 8 characters.</p>
                            </div>
                            <div className="space-y-1.5">
                                <Label htmlFor="link-repeat">Repeat the password</Label>
                                <Input
                                    id="link-repeat"
                                    type="password"
                                    autoComplete="new-password"
                                    aria-invalid={mismatch}
                                    value={repeat}
                                    onChange={(e) => setRepeat(e.target.value)}
                                />
                            </div>
                            {(error || mismatch) && (
                                <p className="text-sm text-red-400">{error ?? 'The two passwords differ'}</p>
                            )}
                            <Button type="submit" className="w-full" disabled={busy || !ready}>
                                {busy && <Loader2 className="animate-spin" />}
                                {isReset ? 'Set password' : 'Create account'}
                            </Button>
                        </form>
                    </>
                )}
            </DialogContent>
        </Dialog>
    );
}
