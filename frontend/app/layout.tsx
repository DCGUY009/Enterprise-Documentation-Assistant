import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Session Docs | Documentation Workspace",
  description: "Review recorded work, author durable process documentation, and export it for your team."
};

export default function RootLayout({
  children
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
