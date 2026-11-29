import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  // Relative asset URLs, so the built page works at "/" or under a path such as "/mlops/".
  base: "./",
  server: { port: 5173, proxy: { "/api": "http://localhost:8000" } },
});
