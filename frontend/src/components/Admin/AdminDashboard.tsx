import { useCallback, useEffect, useState } from 'react';
import { Button } from '@/components/ui/button';
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import {
    ROLES,
    createInvite,
    createResetLink,
    deleteUser,
    fetchInvites,
    fetchSettings,
    fetchUsers,
    linkUrl,
    revokeInvite,
    setUserRole,
    updateSettings,
} from '@/api/auth';
import type { AdminUser, AuthSettings, Invite, NewLink, Role } from '@/api/auth';
import { errorMessage } from '@/api/client';
import { ROLE_INFO } from '@/components/Auth/roleInfo';
import { RoleBadge } from '@/components/Auth/roles';
import { Facts } from '@/components/Facts';
import { UserMenu } from '@/components/Auth/UserMenu';
import { useAuthStore } from '@/store/authStore';
import { cn } from '@/lib/utils';
import { ArrowLeft, Check, Copy, Loader2, Plus } from 'lucide-react';
import { toast } from 'sonner';

// ---- small helpers ----

const UNITS: [number, Intl.RelativeTimeFormatUnit][] = [
    [60, 'second'], [60, 'minute'], [24, 'hour'], [30, 'day'], [12, 'month'], [Infinity, 'year'],
];
const RELATIVE = new Intl.RelativeTimeFormat('en', { numeric: 'auto' });

/** "3 days ago", "in 6 days". */
function relative(iso: string | null): string {
    if (!iso) return 'never';
    let value = (new Date(iso).getTime() - Date.now()) / 1000;
    for (const [size, unit] of UNITS) {
        if (Math.abs(value) < size) return RELATIVE.format(Math.round(value), unit);
        value /= size;
    }
    return iso;
}

function absolute(iso: string | null): string | undefined {
    return iso ? new Date(iso).toLocaleString() : undefined;
}

/** navigator.clipboard only exists on HTTPS and localhost; a lab server reached over
 * plain HTTP needs the old selection-based copy. */
async function copyText(text: string): Promise<boolean> {
    try {
        if (navigator.clipboard && window.isSecureContext) {
            await navigator.clipboard.writeText(text);
            return true;
        }
    } catch { /* fall through */ }
    const area = document.createElement('textarea');
    area.value = text;
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    let ok = false;
    try {
        ok = document.execCommand('copy');
    } catch { /* leave ok false */ }
    area.remove();
    return ok;
}

/** Section label, as in the detail panel. */
function Caption({ children }: { children: React.ReactNode }) {
    return <h2 className="text-xs font-medium text-muted-foreground">{children}</h2>;
}

/** A link that was just created. It cannot be shown again: the server keeps a hash. */
function FreshLink({ link, onDismiss }: { link: NewLink; onDismiss: () => void }) {
    const url = linkUrl(link.token);
    const [copied, setCopied] = useState(false);
    const copy = async () => {
        if (await copyText(url)) {
            setCopied(true);
            setTimeout(() => setCopied(false), 2000);
        } else {
            toast.error('Could not copy. Select the link and copy it by hand.');
        }
    };
    return (
        <div className="rounded-md bg-muted/40 p-2">
            <div className="flex items-center gap-2">
                <input
                    readOnly
                    value={url}
                    onFocus={(e) => e.currentTarget.select()}
                    className="h-7 min-w-0 flex-1 bg-transparent font-mono text-[11px] outline-none"
                />
                <Button size="sm" variant="ghost" onClick={() => void copy()}>
                    {copied ? <Check className="size-3" /> : <Copy className="size-3" />}
                    {copied ? 'Copied' : 'Copy'}
                </Button>
                <Button size="sm" variant="ghost" className="text-muted-foreground" onClick={onDismiss}>
                    Done
                </Button>
            </div>
            <p className="mt-1 text-[11px] text-muted-foreground">
                {link.kind === 'reset' ? `Password reset for ${link.for_user}. ` : ''}
                Shown only once. Valid until {absolute(link.expires_at)}.
            </p>
        </div>
    );
}

// ---- the page ----

export function AdminDashboard() {
    const me = useAuthStore((s) => s.user);
    const setView = useAuthStore((s) => s.setView);
    const refreshMe = useAuthStore((s) => s.refresh);

    const [users, setUsers] = useState<AdminUser[] | null>(null);
    const [invites, setInvites] = useState<Invite[]>([]);
    const [settings, setSettings] = useState<AuthSettings | null>(null);
    const [failed, setFailed] = useState<string | null>(null);
    const [savingSetting, setSavingSetting] = useState(false);

    const [inviteRole, setInviteRole] = useState<Role | 'default'>('default');
    const [inviteDays, setInviteDays] = useState('7');
    const [creating, setCreating] = useState(false);
    const [fresh, setFresh] = useState<NewLink | null>(null);
    const [removing, setRemoving] = useState<AdminUser | null>(null);

    const load = useCallback(async () => {
        try {
            const [u, i, s] = await Promise.all([fetchUsers(), fetchInvites(), fetchSettings()]);
            setUsers(u.users);
            setInvites(i.invites);
            setSettings(s);
            setFailed(null);
        } catch (e) {
            setFailed(errorMessage(e, 'Could not load the administration data'));
        }
    }, []);

    useEffect(() => {
        void load();
    }, [load]);

    const act = async (work: () => Promise<unknown>, done: string, fallback: string) => {
        try {
            await work();
            toast.success(done);
        } catch (e) {
            toast.error(errorMessage(e, fallback));
        }
        await load();
    };

    const saveSetting = async (patch: Partial<AuthSettings>) => {
        setSavingSetting(true);
        try {
            setSettings(await updateSettings(patch));
            void refreshMe();
        } catch (e) {
            toast.error(errorMessage(e, 'Could not save the setting'));
        } finally {
            setSavingSetting(false);
        }
    };

    const newInvite = async () => {
        setCreating(true);
        try {
            setFresh(await createInvite(inviteRole === 'default' ? null : inviteRole, Number(inviteDays)));
            await load();
        } catch (e) {
            toast.error(errorMessage(e, 'Could not create the link'));
        } finally {
            setCreating(false);
        }
    };

    const newReset = async (user: AdminUser) => {
        try {
            setFresh(await createResetLink(user.id));
            await load();
            document.getElementById('admin-links')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        } catch (e) {
            toast.error(errorMessage(e, 'Could not create the reset link'));
        }
    };

    const pending = invites.filter((i) => !i.used_at);
    const used = invites.filter((i) => i.used_at);
    const admins = users?.filter((u) => u.role === 'admin').length ?? 0;
    const canRun = users?.filter((u) => u.role !== 'read').length ?? 0;
    const th = 'py-1.5 pr-4 text-left font-medium text-muted-foreground';
    const td = 'py-1 pr-4';
    const quiet = 'h-7 text-xs text-muted-foreground';

    return (
        <div className="flex h-full flex-col">
            <div className="flex h-12 shrink-0 items-center gap-3 border-b bg-card px-3">
                <button
                    onClick={() => setView('app')}
                    className="flex cursor-pointer items-center gap-1.5 text-xs text-muted-foreground transition-colors hover:text-foreground"
                >
                    <ArrowLeft size={14} />
                    Runs
                </button>
                <div className="h-5 w-px bg-border" />
                <span className="text-sm font-semibold">Administration</span>
                <div className="flex-1" />
                <UserMenu />
            </div>

            <div className="flex-1 overflow-y-auto">
                <div className="mx-auto max-w-3xl px-6 py-6 text-xs">
                    {failed && <p className="mb-4 text-red-400">{failed}</p>}

                    {!users || !settings ? (
                        !failed && (
                            <div className="flex items-center gap-1.5 text-[11px] text-muted-foreground">
                                <Loader2 size={11} className="animate-spin" /> Loading…
                            </div>
                        )
                    ) : (
                        <div className="space-y-6">
                            <Facts
                                className="text-muted-foreground"
                                items={[
                                    <span key="people">{users.length} {users.length === 1 ? 'person' : 'people'}</span>,
                                    <span key="admins">{admins} admin{admins === 1 ? '' : 's'}</span>,
                                    <span key="run">{canRun} can run things</span>,
                                    <span key="links">{pending.length} open link{pending.length === 1 ? '' : 's'}</span>,
                                    <span key="anon" className={settings.anonymous_read ? '' : 'text-foreground'}>
                                        logged-out visitors {settings.anonymous_read ? 'can read' : 'are locked out'}
                                    </span>,
                                ]}
                            />

                            <section className="space-y-3 border-t pt-4">
                                <Caption>Access</Caption>
                                <div className="flex items-start justify-between gap-6">
                                    <div>
                                        <div>Logged-out visitors</div>
                                        <p className="mt-0.5 text-[11px] text-muted-foreground">
                                            {settings.anonymous_read
                                                ? 'Anyone who can reach this server sees every problem, kernel, prompt and log. Changing anything still needs an account.'
                                                : 'Without an account a visitor sees only the login page.'}
                                        </p>
                                    </div>
                                    <Select
                                        value={settings.anonymous_read ? 'read' : 'none'}
                                        disabled={savingSetting}
                                        onValueChange={(v) => void saveSetting({ anonymous_read: v === 'read' })}
                                    >
                                        <SelectTrigger size="sm" className="w-[140px] shrink-0">
                                            <SelectValue />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="read" className="text-xs">Can read</SelectItem>
                                            <SelectItem value="none" className="text-xs">Login page only</SelectItem>
                                        </SelectContent>
                                    </Select>
                                </div>
                                <div className="flex items-start justify-between gap-6">
                                    <div>
                                        <div>Role for new accounts</div>
                                        <p className="mt-0.5 text-[11px] text-muted-foreground">
                                            What an invite link grants when it does not name a role.{' '}
                                            {ROLE_INFO[settings.default_role].can}
                                        </p>
                                    </div>
                                    <Select
                                        value={settings.default_role}
                                        disabled={savingSetting}
                                        onValueChange={(v) => void saveSetting({ default_role: v as Role })}
                                    >
                                        <SelectTrigger size="sm" className="w-[140px] shrink-0">
                                            <SelectValue />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {ROLES.map((r) => (
                                                <SelectItem key={r} value={r} className="text-xs">{ROLE_INFO[r].label}</SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                </div>
                            </section>

                            <section className="space-y-2 border-t pt-4">
                                <Caption>People</Caption>
                                <table className="w-full">
                                    <thead>
                                        <tr>
                                            <th className={th}>Account</th>
                                            <th className={th}>Role</th>
                                            <th className={th}>Last login</th>
                                            <th className={th}>Joined</th>
                                            <th />
                                        </tr>
                                    </thead>
                                    <tbody>
                                        {users.map((u) => {
                                            const self = u.username === me?.username;
                                            const lastAdmin = u.role === 'admin' && admins === 1;
                                            return (
                                                <tr key={u.id} className="h-9 border-t">
                                                    <td className={td}>
                                                        <span className="font-medium">{u.username}</span>
                                                        {self && <span className="ml-1.5 text-muted-foreground">(you)</span>}
                                                    </td>
                                                    <td className={td}>
                                                        {self || lastAdmin ? (
                                                            <span className="pl-1" title={self ? 'Another admin has to change your role' : 'The last admin cannot be demoted'}>
                                                                <RoleBadge role={u.role} />
                                                            </span>
                                                        ) : (
                                                            <Select
                                                                value={u.role}
                                                                onValueChange={(role) =>
                                                                    void act(
                                                                        () => setUserRole(u.id, role as Role),
                                                                        `${u.username} is now ${role}`,
                                                                        'Could not change the role',
                                                                    )
                                                                }
                                                            >
                                                                <SelectTrigger size="sm" className="-ml-2.5 w-[92px] border-transparent bg-transparent shadow-none hover:border-input dark:bg-transparent">
                                                                    <SelectValue />
                                                                </SelectTrigger>
                                                                <SelectContent>
                                                                    {ROLES.map((r) => (
                                                                        <SelectItem key={r} value={r} className="text-xs">
                                                                            <RoleBadge role={r} />
                                                                        </SelectItem>
                                                                    ))}
                                                                </SelectContent>
                                                            </Select>
                                                        )}
                                                    </td>
                                                    <td className={cn(td, 'text-muted-foreground')} title={absolute(u.last_login)}>
                                                        {relative(u.last_login)}
                                                    </td>
                                                    <td className={cn(td, 'text-muted-foreground')} title={absolute(u.created_at)}>
                                                        {relative(u.created_at)}
                                                    </td>
                                                    <td className="py-1">
                                                        <div className="-mr-2 flex justify-end gap-0.5">
                                                            <Button
                                                                variant="ghost"
                                                                size="sm"
                                                                className={quiet}
                                                                title="Create a one-time link that lets this person choose a new password"
                                                                onClick={() => void newReset(u)}
                                                            >
                                                                Reset link
                                                            </Button>
                                                            <Button
                                                                variant="ghost"
                                                                size="sm"
                                                                className={cn(quiet, 'hover:bg-red-500/10 hover:text-red-300')}
                                                                disabled={self || lastAdmin}
                                                                title={self ? 'You cannot remove yourself' : lastAdmin ? 'The last admin cannot be removed' : 'Remove this account'}
                                                                onClick={() => setRemoving(u)}
                                                            >
                                                                Remove
                                                            </Button>
                                                        </div>
                                                    </td>
                                                </tr>
                                            );
                                        })}
                                    </tbody>
                                </table>
                            </section>

                            <section id="admin-links" className="scroll-mt-6 space-y-2 border-t pt-4">
                                <Caption>Invite links</Caption>
                                <p className="text-[11px] text-muted-foreground">
                                    Each link creates one account, then stops working. Send it to the person yourself.
                                </p>
                                <div className="flex flex-wrap items-center gap-2">
                                    <Select value={inviteRole} onValueChange={(v) => setInviteRole(v as Role | 'default')}>
                                        <SelectTrigger size="sm" className="w-[150px]">
                                            <SelectValue />
                                        </SelectTrigger>
                                        <SelectContent>
                                            <SelectItem value="default" className="text-xs">
                                                Default ({ROLE_INFO[settings.default_role].label})
                                            </SelectItem>
                                            {ROLES.map((r) => (
                                                <SelectItem key={r} value={r} className="text-xs">{ROLE_INFO[r].label}</SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                    <Select value={inviteDays} onValueChange={setInviteDays}>
                                        <SelectTrigger size="sm" className="w-[150px]">
                                            <SelectValue />
                                        </SelectTrigger>
                                        <SelectContent>
                                            {[['1', 'Valid for 1 day'], ['7', 'Valid for 7 days'], ['30', 'Valid for 30 days']].map(([v, l]) => (
                                                <SelectItem key={v} value={v} className="text-xs">{l}</SelectItem>
                                            ))}
                                        </SelectContent>
                                    </Select>
                                    <Button size="sm" variant="outline" disabled={creating} onClick={() => void newInvite()}>
                                        {creating ? <Loader2 className="size-3 animate-spin" /> : <Plus className="size-3" />}
                                        Create link
                                    </Button>
                                </div>
                                {fresh && <FreshLink link={fresh} onDismiss={() => setFresh(null)} />}

                                {pending.length > 0 && (
                                    <ul>
                                        {pending.map((i) => (
                                            <li key={i.id} className="flex h-9 items-center justify-between gap-4 border-t">
                                                <Facts
                                                    items={[
                                                        i.kind === 'reset' ? (
                                                            <span key="what">Password reset for <span className="font-medium">{i.for_user}</span></span>
                                                        ) : (
                                                            <span key="what" className="inline-flex items-center gap-1.5">
                                                                New account as <RoleBadge role={i.role ?? settings.default_role} />
                                                                {!i.role && <span className="text-muted-foreground">(default)</span>}
                                                            </span>
                                                        ),
                                                        <span key="by" className="text-muted-foreground" title={absolute(i.created_at)}>
                                                            {relative(i.created_at)} by {i.created_by}
                                                        </span>,
                                                        <span key="exp" className="text-muted-foreground" title={absolute(i.expires_at)}>
                                                            expires {relative(i.expires_at)}
                                                        </span>,
                                                    ]}
                                                />
                                                <Button
                                                    variant="ghost"
                                                    size="sm"
                                                    className={cn(quiet, '-mr-2 shrink-0 hover:bg-red-500/10 hover:text-red-300')}
                                                    onClick={() => void act(() => revokeInvite(i.id), 'Link revoked', 'Could not revoke the link')}
                                                >
                                                    Revoke
                                                </Button>
                                            </li>
                                        ))}
                                    </ul>
                                )}

                                {used.length > 0 && (
                                    <div className="pt-2">
                                        <Caption>Recently used</Caption>
                                        <ul className="mt-1 space-y-0.5 text-[11px] text-muted-foreground">
                                            {used.map((i) => (
                                                <li key={i.id} title={absolute(i.used_at)}>
                                                    <span className="text-foreground">{i.used_by}</span>{' '}
                                                    {i.kind === 'reset' ? 'reset their password' : 'joined'} {relative(i.used_at)},
                                                    on a link from {i.created_by}
                                                </li>
                                            ))}
                                        </ul>
                                    </div>
                                )}
                            </section>
                        </div>
                    )}
                </div>
            </div>

            <Dialog open={removing !== null} onOpenChange={(o) => !o && setRemoving(null)}>
                <DialogContent className="sm:max-w-sm">
                    <DialogHeader>
                        <DialogTitle>Remove {removing?.username}?</DialogTitle>
                        <DialogDescription>
                            The account is deleted and logged out everywhere. Runs it started keep going. To let the
                            person back in you would send a new invite.
                        </DialogDescription>
                    </DialogHeader>
                    <DialogFooter className="gap-2 sm:gap-2">
                        <Button variant="outline" size="sm" onClick={() => setRemoving(null)}>Cancel</Button>
                        <Button
                            variant="destructive"
                            size="sm"
                            onClick={() => {
                                const u = removing;
                                setRemoving(null);
                                if (u) void act(() => deleteUser(u.id), `${u.username} removed`, 'Could not remove the account');
                            }}
                        >
                            Remove account
                        </Button>
                    </DialogFooter>
                </DialogContent>
            </Dialog>
        </div>
    );
}
