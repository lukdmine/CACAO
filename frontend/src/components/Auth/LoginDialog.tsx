import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog';
import { useAuthStore } from '@/store/authStore';
import { LoginForm } from './LoginForm';

export function LoginDialog() {
    const open = useAuthStore((s) => s.loginOpen);
    const openLogin = useAuthStore((s) => s.openLogin);
    return (
        <Dialog open={open} onOpenChange={openLogin}>
            <DialogContent className="sm:max-w-sm">
                <DialogHeader>
                    <DialogTitle>Log in</DialogTitle>
                    <DialogDescription>
                        Starting, stopping and editing need an account with the write role.
                    </DialogDescription>
                </DialogHeader>
                <LoginForm />
            </DialogContent>
        </Dialog>
    );
}
