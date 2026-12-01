import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { changePassword } from '@/api/auth';
import { errorMessage } from '@/api/client';
import { useAuthStore } from '@/store/authStore';
import { ChevronDown, KeyRound, LogIn, LogOut, ShieldCheck, TriangleAlert } from 'lucide-react';
import { toast } from 'sonner';
import { RoleBadge } from './roles';

function PasswordDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (o: boolean) => void }) {
    const [current, setCurrent] = useState('');
    const [next, setNext] = useState('');
    const [error, setError] = useState<string | null>(null);
    const [busy, setBusy] = useState(false);

    const submit = async (e: React.FormEvent) => {
        e.preventDefault();
        setBusy(true);
        setError(null);
        try {
            await changePassword(current, next);
            toast.success('Password changed. Your other sessions were logged out.');
            setCurrent('');
            setNext('');
            onOpenChange(false);
        } catch (err) {
            setError(errorMessage(err, 'Could not change the password'));
        } finally {
            setBusy(false);
        }
    };

    return (
        <Dialog open={open} onOpenChange={onOpenChange}>
            <DialogContent className="sm:max-w-sm">
                <DialogHeader>
                    <DialogTitle>Change password</DialogTitle>
                    <DialogDescription>Every other session of this account is logged out.</DialogDescription>
                </DialogHeader>
                <form onSubmit={submit} className="space-y-4">
                    <div className="space-y-1.5">
                        <Label htmlFor="pw-current">Current password</Label>
                        <Input id="pw-current" type="password" autoComplete="current-password" value={current} onChange={(e) => setCurrent(e.target.value)} />
                    </div>
                    <div className="space-y-1.5">
                        <Label htmlFor="pw-new">New password</Label>
                        <Input id="pw-new" type="password" autoComplete="new-password" value={next} onChange={(e) => setNext(e.target.value)} />
                        <p className="text-xs text-muted-foreground">At least 8 characters.</p>
                    </div>
                    {error && <p className="text-sm text-red-400">{error}</p>}
                    <DialogFooter>
                        <Button type="button" variant="outline" size="sm" onClick={() => onOpenChange(false)}>Cancel</Button>
                        <Button type="submit" size="sm" disabled={busy || !current || next.length < 8}>Change password</Button>
                    </DialogFooter>
                </form>
            </DialogContent>
        </Dialog>
    );
}

/** The right end of the toolbar: who is logged in, or the way to log in. */
export function UserMenu() {
    const user = useAuthStore((s) => s.user);
    const setupMode = useAuthStore((s) => s.setupMode);
    const loaded = useAuthStore((s) => s.loaded);
    const openLogin = useAuthStore((s) => s.openLogin);
    const logout = useAuthStore((s) => s.logout);
    const setView = useAuthStore((s) => s.setView);
    const [open, setOpen] = useState(false);
    const [passwordOpen, setPasswordOpen] = useState(false);
    const ref = useRef<HTMLDivElement>(null);

    useEffect(() => {
        if (!open) return;
        const away = (e: MouseEvent) => {
            if (!ref.current?.contains(e.target as Node)) setOpen(false);
        };
        const esc = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false);
        document.addEventListener('mousedown', away);
        document.addEventListener('keydown', esc);
        return () => {
            document.removeEventListener('mousedown', away);
            document.removeEventListener('keydown', esc);
        };
    }, [open]);

    if (!loaded) return null;
    if (setupMode) {
        return (
            <span
                className="flex items-center gap-1.5 text-xs text-amber-400"
                title="No account exists, so anyone who can reach this server can start runs. Create the first admin with: python server.py --create-admin NAME"
            >
                <TriangleAlert size={13} />
                Open access
            </span>
        );
    }
    if (!user) {
        return (
            <Button variant="outline" size="sm" onClick={() => openLogin(true)}>
                <LogIn />
                Log in
            </Button>
        );
    }

    const item = 'flex w-full items-center gap-2 rounded px-2 py-1.5 text-left text-xs hover:bg-accent cursor-pointer';
    return (
        <div ref={ref} className="relative">
            <button
                onClick={() => setOpen((o) => !o)}
                className="flex items-center gap-1.5 rounded-md px-2 py-1 text-muted-foreground hover:text-foreground cursor-pointer"
                aria-haspopup="menu"
                aria-expanded={open}
            >
                <span className="text-xs font-medium">{user.username}</span>
                <ChevronDown size={12} />
            </button>
            {open && (
                <div role="menu" className="absolute right-0 top-full z-50 mt-1.5 w-52 rounded-md border bg-popover p-1 text-xs shadow-lg">
                    <div className="flex items-center justify-between gap-2 px-2 py-1.5">
                        <span className="truncate font-medium">{user.username}</span>
                        <RoleBadge role={user.role} />
                    </div>
                    <div className="my-1 h-px bg-border" />
                    {user.role === 'admin' && (
                        <button role="menuitem" className={item} onClick={() => { setOpen(false); setView('admin'); }}>
                            <ShieldCheck size={12} className="text-muted-foreground" />
                            Administration
                        </button>
                    )}
                    <button role="menuitem" className={item} onClick={() => { setOpen(false); setPasswordOpen(true); }}>
                        <KeyRound size={12} className="text-muted-foreground" />
                        Change password
                    </button>
                    <button role="menuitem" className={item} onClick={() => { setOpen(false); void logout(); }}>
                        <LogOut size={12} className="text-muted-foreground" />
                        Log out
                    </button>
                </div>
            )}
            <PasswordDialog open={passwordOpen} onOpenChange={setPasswordOpen} />
        </div>
    );
}
