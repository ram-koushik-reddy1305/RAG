/** @type {import('next').NextConfig} */

// STATIC_EXPORT=1 builds plain HTML/JS into frontend/out, which the FastAPI
// backend serves itself (one container, one URL; used for the deployed demo).
// The UI is fully client-side, so nothing is lost.
const staticExport = process.env.STATIC_EXPORT === "1";

const nextConfig = staticExport
  ? { output: "export", images: { unoptimized: true } }
  : {
      images: {
        remotePatterns: [{ protocol: "http", hostname: "localhost", port: "8000", pathname: "/figures/**" }],
      },
    };

export default nextConfig;
