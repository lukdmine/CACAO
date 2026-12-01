import { LoginForm } from './LoginForm';

/** The whole page when logged-out visitors are not allowed to read. */
export function LoginScreen() {
    return (
        <div className="dark h-screen w-screen bg-background text-foreground flex items-center justify-center p-6">
            <div className="w-full max-w-sm">
                <div className="mb-6">
                    <h1 className="text-lg font-semibold leading-tight">CUDA Agentic Optimizer</h1>
                    <p className="text-sm text-muted-foreground">Log in to continue</p>
                </div>
                <div className="rounded-xl border bg-card p-6 shadow-lg">
                    <LoginForm />
                </div>
            </div>
        </div>
    );
}
