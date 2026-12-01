import { useCanWrite } from '@/store/authStore';
import { useAppStore } from '@/store/appStore';
import { ScrollArea } from '@/components/ui/scroll-area';
import { Separator } from '@/components/ui/separator';
import { NewProblemDialog } from './NewProblemDialog';
import { CloneDialog } from './CloneDialog';
import { ChevronLeft, ChevronRight, Trash2, Edit2, Copy } from 'lucide-react';
import type { Problem } from '@/api/types.generated';
import { deleteProblem } from '@/api/client';
import { refreshProblems } from '@/api/hooks';
import { toast } from 'sonner';

import { useState } from 'react';

// The problem list has its own three states, none of them an iteration phase.
const PROBLEM_TONE: Record<string, { text: string; dot: string; animate?: boolean }> = {
    running: { text: 'text-amber-400', dot: 'bg-amber-400', animate: true },
    completed: { text: 'text-emerald-400', dot: 'bg-emerald-400' },
};
const IDLE_TONE = { text: 'text-muted-foreground', dot: 'bg-muted-foreground/50' };

/** Fold clones and model variants under the problem they came from.
 *
 * `flood_gpt` and `flood_copy` are variants of `flood` when a problem named `flood`
 * exists: a name is a variant of the shortest other name it extends with an
 * underscore. A family with no base problem (`moving_average_bell` and
 * `moving_average_demo`, with no `moving_average`) stays ungrouped, since there is
 * nothing to fold it under. Order follows the incoming list.
 */
function groupProblems(problems: Problem[]): { root: Problem; variants: Problem[] }[] {
    const names = problems.map((p) => p.name);
    const rootOf = (name: string) =>
        names
            .filter((other) => other !== name && name.startsWith(other + '_'))
            .sort((a, b) => a.length - b.length)[0] ?? name;
    const groups = new Map<string, { root: Problem; variants: Problem[] }>();
    for (const p of problems) if (rootOf(p.name) === p.name) groups.set(p.name, { root: p, variants: [] });
    for (const p of problems) {
        const root = rootOf(p.name);
        if (root !== p.name) groups.get(root)?.variants.push(p);
    }
    return [...groups.values()];
}

export function ProblemSidebar() {
    const problems = useAppStore((s) => s.problems);
    const activeProblem = useAppStore((s) => s.activeProblem);
    const setActiveProblem = useAppStore((s) => s.setActiveProblem);
    const sidebarOpen = useAppStore((s) => s.sidebarOpen);
    const toggleSidebar = useAppStore((s) => s.toggleSidebar);
    const [cloneTarget, setCloneTarget] = useState<string | null>(null);
    const canWrite = useCanWrite();
    // Groups the user opened by hand. The one holding the active problem is open anyway.
    const [expanded, setExpanded] = useState<Set<string>>(new Set());
    const toggleGroup = (root: string) =>
        setExpanded((prev) => {
            const next = new Set(prev);
            if (!next.delete(root)) next.add(root);
            return next;
        });

    async function handleDelete(e: React.MouseEvent, name: string) {
        e.stopPropagation();
        if (confirm(`Are you sure you want to delete problem '${name}'? This cannot be undone.`)) {
            try {
                await deleteProblem(name);
                if (activeProblem === name) {
                    setActiveProblem(null);
                }
                await refreshProblems();
            } catch (err) {
                toast.error(err instanceof Error ? err.message : 'Failed to delete problem');
            }
        }
    }

    const renderRow = (problem: Problem, variantLabel?: string) => {
        const isActive = problem.name === activeProblem;
        const tone = PROBLEM_TONE[problem.status] ?? IDLE_TONE;
        return (
                            <div
                                key={problem.name}
                                onClick={() => setActiveProblem(problem.name)}
                                className={`group relative cursor-pointer rounded-md px-2.5 transition-colors ${
                                    variantLabel ? 'py-1' : 'py-2'
                                } ${isActive ? 'bg-accent' : 'hover:bg-accent/50'}`}
                            >
                                <div className="flex items-center justify-between gap-2 min-w-0">
                                    <span
                                        className={`truncate ${variantLabel ? 'text-xs' : 'text-sm'} ${isActive ? 'font-medium' : ''}`}
                                        title={problem.name}
                                    >
                                        {variantLabel ?? problem.name}
                                    </span>
                                    <span className={`flex shrink-0 items-center gap-1 text-[10px] ${tone.text}`}>
                                        <span
                                            className={`inline-block size-1.5 rounded-full ${tone.dot} ${
                                                tone.animate ? 'animate-pulse' : ''
                                            }`}
                                        />
                                        {problem.status}
                                    </span>
                                </div>
                                {!variantLabel && problem.description && (
                                    <p
                                        className="mt-0.5 line-clamp-2 break-words pr-16 text-[11px] text-muted-foreground"
                                        title={problem.description}
                                    >
                                        {problem.description}
                                    </p>
                                )}
                                {canWrite && <div
                                    className={`absolute right-1.5 flex gap-0.5 opacity-0 transition-opacity group-hover:opacity-100 ${
                                        // A variant row is one line: the actions sit over its status.
                                        variantLabel ? 'inset-y-0 items-center rounded-r-md bg-accent pl-1' : 'bottom-1.5'
                                    }`}
                                >
                                    <div onClick={(e) => e.stopPropagation()}>
                                        <NewProblemDialog
                                            mode="edit"
                                            editProblemName={problem.name}
                                            trigger={
                                                <button
                                                    className="text-muted-foreground hover:text-primary p-1"
                                                    title="Edit problem"
                                                >
                                                    <Edit2 size={13} />
                                                </button>
                                            }
                                        />
                                    </div>
                                    <button
                                        onClick={(e) => { e.stopPropagation(); setCloneTarget(problem.name); }}
                                        className="text-muted-foreground hover:text-primary p-1 cursor-pointer"
                                        title="Clone problem"
                                    >
                                        <Copy size={13} />
                                    </button>
                                    <button
                                        onClick={(e) => handleDelete(e, problem.name)}
                                        className="text-muted-foreground hover:text-destructive p-1 cursor-pointer"
                                        title="Delete problem"
                                    >
                                        <Trash2 size={13} />
                                    </button>
                                </div>}
                            </div>
        );
    };

    if (!sidebarOpen) return null;

    return (
        <div className="w-80 border-r bg-card flex flex-col h-full min-h-0 overflow-hidden">
            {/* Header */}
            <div className="p-3 flex items-center justify-between border-b">
                <h2 className="font-semibold text-sm">Problems</h2>
                <button onClick={toggleSidebar} className="text-muted-foreground hover:text-foreground transition-colors cursor-pointer">
                    <ChevronLeft size={16} />
                </button>
            </div>

            {/* Problem list */}
            <ScrollArea className="flex-1 min-h-0">
                <div className="p-2 space-y-0.5">
                    {groupProblems(problems).map(({ root, variants }) => {
                        const holdsActive = variants.some((v) => v.name === activeProblem);
                        const open = holdsActive || expanded.has(root.name);
                        return (
                            <div key={root.name}>
                                {renderRow(root)}
                                {variants.length > 0 && (
                                    <button
                                        onClick={() => toggleGroup(root.name)}
                                        // The group that holds the selected problem stays open.
                                        disabled={holdsActive}
                                        className="flex w-full cursor-pointer items-center gap-1 px-2.5 pb-1 text-[11px] text-muted-foreground transition-colors hover:text-foreground disabled:cursor-default disabled:hover:text-muted-foreground"
                                    >
                                        <ChevronRight size={11} className={`transition-transform ${open ? 'rotate-90' : ''}`} />
                                        {variants.length} variant{variants.length === 1 ? '' : 's'}
                                    </button>
                                )}
                                {open && variants.length > 0 && (
                                    <div className="mb-1 ml-3.5 space-y-0.5 border-l pl-1.5">
                                        {variants.map((v) => renderRow(v, v.name.slice(root.name.length + 1)))}
                                    </div>
                                )}
                            </div>
                        );
                    })}
                </div>
            </ScrollArea>

            <Separator />

            {/* New problem button */}
            {canWrite && (
                <div className="p-2">
                    <NewProblemDialog />
                </div>
            )}

            <CloneDialog
                sourceName={cloneTarget ?? ""}
                open={cloneTarget !== null}
                onOpenChange={(v) => { if (!v) setCloneTarget(null); }}
            />
        </div>
    );
}
