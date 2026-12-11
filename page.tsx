import AppShell from "@/components/AppShell";
import DashboardContent from "@/components/DashboardContent";

export const dynamic = "force-dynamic";

export default function DashboardPage() {
  return (
    <AppShell title="Operations Dashboard" subtitle="Real-time disaster intelligence overview">
      <DashboardContent />
    </AppShell>
  );
}
