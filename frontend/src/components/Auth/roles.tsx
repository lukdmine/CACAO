import type { Role } from '@/api/auth';
import { cn } from '@/lib/utils';
import { ROLE_INFO } from './roleInfo';

/** A role the way the rest of the app shows a status: a dot and a word, not a chip. */
export function RoleBadge({ role, className }: { role: Role; className?: string }) {
    const info = ROLE_INFO[role];
    return (
        <span className={cn('inline-flex items-center gap-1.5 text-xs', className)}>
            <span className={cn('inline-block size-1.5 rounded-full', info.dot)} />
            {info.label}
        </span>
    );
}
