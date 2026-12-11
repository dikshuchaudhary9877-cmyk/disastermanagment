export async function register() {
  // Skip instrumentation entirely to avoid startup issues
  // Seeding should be done manually via: npx tsx src/db/seed.ts
  console.log("🚀 DisasterSense AI starting...");
}
