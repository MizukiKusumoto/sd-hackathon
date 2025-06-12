/** @type {import('next').NextConfig} */
const nextConfig = {
  async redirects() {
    return [
      {
        source: '/',
        destination: '/home',
        permanent: true,
      },
    ];
  },
  env: {
    AI_API_URL: process.env.AI_API_URL,
    MOSAIC_API_URL: process.env.MOSAIC_API_URL,
  },
};

export default nextConfig;
