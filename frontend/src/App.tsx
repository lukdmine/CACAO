import { Toaster } from 'sonner';
import { TooltipProvider } from '@/components/ui/tooltip';
import { ResizablePanelGroup, ResizablePanel, ResizableHandle } from '@/components/ui/resizable';
import { Toolbar } from '@/components/Layout/Toolbar';
import { LogPanel } from '@/components/Layout/LogPanel';
import { ProblemSidebar } from '@/components/Sidebar/ProblemSidebar';
import { TreeCanvas } from '@/components/Tree/TreeCanvas';
import { DetailPanel } from '@/components/Detail/DetailPanel';
import { AdminDashboard } from '@/components/Admin/AdminDashboard';
import { LinkDialog } from '@/components/Auth/LinkDialog';
import { LoginDialog } from '@/components/Auth/LoginDialog';
import { LoginScreen } from '@/components/Auth/LoginScreen';
import { useSelectedNode } from '@/store/appStore';
import { useAuthStore } from '@/store/authStore';
import { usePollProblems, usePollTree, useFetchModels } from '@/api/hooks';
import { useEffect } from 'react';

// How often the session is re-read, so a role change or a removed account made by an
// admin shows up in an open page without a reload.
const AUTH_POLL_MS = 30_000;

function App() {
  const loaded = useAuthStore((s) => s.loaded);
  const user = useAuthStore((s) => s.user);
  const anonymousRead = useAuthStore((s) => s.anonymousRead);
  const view = useAuthStore((s) => s.view);
  const refresh = useAuthStore((s) => s.refresh);

  useEffect(() => {
    void refresh();
    const timer = setInterval(() => void refresh(), AUTH_POLL_MS);
    return () => clearInterval(timer);
  }, [refresh]);

  // Nothing is rendered until the server has said who this is: the main view polls
  // the API as soon as it mounts, and those calls are refused while locked out.
  let body: React.ReactNode = null;
  if (loaded) {
    if (!user && !anonymousRead) body = <LoginScreen />;
    else if (view === 'admin' && user?.role === 'admin') {
      body = (
        <div className="h-screen w-screen bg-background text-foreground overflow-hidden dark">
          <AdminDashboard />
        </div>
      );
    } else body = <MainView />;
  }

  return (
    <TooltipProvider>
      <div className="dark">
        {body}
        <LoginDialog />
        <LinkDialog />
      </div>
      <Toaster theme="dark" position="bottom-right" richColors closeButton />
    </TooltipProvider>
  );
}

function MainView() {
  const selectedNode = useSelectedNode();

  // Start polling the backend
  usePollProblems();
  usePollTree();
  useFetchModels();

  return (
      <div className="h-screen w-screen flex flex-col bg-background text-foreground overflow-hidden dark">
        {/* Toolbar */}
        <Toolbar />

        {/* Main content — resizable panels */}
        <ResizablePanelGroup orientation="horizontal" className="flex-1">
          {/* Left sidebar (fixed) */}
          <ProblemSidebar />

          {/* Center: Tree canvas */}
          <ResizablePanel defaultSize={selectedNode ? 60 : 100} minSize={20}>
            <TreeCanvas />
          </ResizablePanel>

          {/* Right: Detail panel (resizable) */}
          {selectedNode && (
            <>
              <ResizableHandle withHandle className="bg-border hover:bg-primary/20 transition-colors" />
              <ResizablePanel defaultSize={40} minSize={15} maxSize={1000} className="bg-card">
                <DetailPanel />
              </ResizablePanel>
            </>
          )}
        </ResizablePanelGroup>

        {/* Bottom: Log panel */}
        <LogPanel />
      </div>
  );
}

export default App;
