import type { Role } from '@/api/auth';

export const ROLE_INFO: Record<Role, { label: string; can: string; dot: string }> = {
    read: { label: 'Read', can: 'View problems, runs, kernels and logs.', dot: 'bg-sky-400' },
    write: { label: 'Write', can: 'Also start and stop runs, and edit problems.', dot: 'bg-emerald-400' },
    admin: { label: 'Admin', can: 'Also manage people, invite links and these settings.', dot: 'bg-amber-400' },
};
