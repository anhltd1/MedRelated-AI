import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MedRelate AI",
  description: "Graph RAG-powered pharmaceutical assistant",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className="h-full">
      <body className="h-full bg-slate-900 text-slate-100 antialiased">
        {children}
      </body>
    </html>
  );
}
