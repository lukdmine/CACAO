import { useState } from 'react';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Label } from '@/components/ui/label';
import { errorMessage } from '@/api/client';
import { useAuthStore } from '@/store/authStore';
import { Loader2 } from 'lucide-react';

/** The username and password fields, shared by the dialog and the full-page screen. */
export function LoginForm({ autoFocus = true }: { autoFocus?: boolean }) {
    const login = useAuthStore((s) => s.login);
    const [username, setUsername] = useState('');
    const [password, setPassword] = useState('');
    const [error, setError] = useState<string | null>(null);
    const [busy, setBusy] = useState(false);

    const submit = async (e: React.FormEvent) => {
        e.preventDefault();
        setBusy(true);
        setError(null);
        try {
            await login(username.trim(), password);
        } catch (err) {
            setError(errorMessage(err, 'Could not reach the server'));
        } finally {
            setBusy(false);
        }
    };

    return (
        <form onSubmit={submit} className="space-y-4">
            <div className="space-y-1.5">
                <Label htmlFor="login-username">Username</Label>
                <Input
                    id="login-username"
                    autoFocus={autoFocus}
                    autoComplete="username"
                    value={username}
                    onChange={(e) => setUsername(e.target.value)}
                />
            </div>
            <div className="space-y-1.5">
                <Label htmlFor="login-password">Password</Label>
                <Input
                    id="login-password"
                    type="password"
                    autoComplete="current-password"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                />
            </div>
            {error && <p className="text-sm text-red-400">{error}</p>}
            <Button type="submit" className="w-full" disabled={busy || !username.trim() || !password}>
                {busy && <Loader2 className="animate-spin" />}
                Log in
            </Button>
            <p className="text-xs text-muted-foreground">
                No account? Accounts are created from an invite link. Ask an admin for one.
            </p>
        </form>
    );
}
