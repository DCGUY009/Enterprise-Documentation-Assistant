/** @type {import('next').NextConfig} */
const backendInternalUrl = (process.env.BACKEND_INTERNAL_URL ?? "http://localhost:8000").replace(
  /\/+$/,
  ""
);
const proxyUploadMaxBodySize = process.env.PROXY_UPLOAD_MAX_BODY_SIZE ?? "2gb";

const nextConfig = {
  output: "standalone",
  // Next 15 otherwise truncates rewritten request bodies at 10 MB. Video and
  // transcript uploads pass through this same-origin proxy, so keep the limit
  // configurable and large enough for normal session recordings.
  experimental: {
    middlewareClientMaxBodySize: proxyUploadMaxBodySize
  },
  async rewrites() {
    return [
      {
        source: "/api/backend/:path*",
        destination: `${backendInternalUrl}/:path*`
      }
    ];
  }
};

export default nextConfig;
