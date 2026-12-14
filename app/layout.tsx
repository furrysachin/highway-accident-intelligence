import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Highway Accident Intelligence",
  description: "Explore Indian highway accident records and estimate retrospective severity classes.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
