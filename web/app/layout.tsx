import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "Andaaz Se | Dadi's Video to Beginner Recipe",
  description:
    "Align Dadi's Hinglish cooking commentary with visual pan cues, calibrated ranges, and sensory checkpoints.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen flex flex-col antialiased">
        <header className="border-b border-[#e5dccf] bg-white/90 backdrop-blur-sm">
          <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6">
            <Link
              href="/"
              className="flex items-center gap-2.5 text-lg font-semibold tracking-tight text-stone-900 hover:text-orange-800"
            >
              <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-orange-700 text-sm font-bold text-white">
                AS
              </span>
              <span>Andaaz Se</span>
            </Link>
            <nav aria-label="Primary">
              <ul className="flex items-center gap-5 text-sm font-medium text-stone-700">
                <li>
                  <Link href="/" className="hover:text-orange-800">
                    Upload &amp; Sessions
                  </Link>
                </li>
              </ul>
            </nav>
          </div>
        </header>

        <main id="main-content" className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 sm:px-6">
          {children}
        </main>

        <footer className="border-t border-[#e5dccf] bg-[#f5efe6]/70">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 py-4 text-xs text-stone-600 sm:px-6">
            <p>Andaaz Se — Audio gives WHEN, video gives WHAT.</p>
            <p>Powered by Amazon S3, Amazon Transcribe, Strands Agents, and Amazon Bedrock</p>
          </div>
        </footer>
      </body>
    </html>
  );
}
