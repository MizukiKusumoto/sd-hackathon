import { Box } from '@mui/material';

export default async function RootLayout({ children }) {
  return (
    <div
      className={`sign-in`}
      style={{
        position: 'absolute',
        top: 0,
        left: 0,
        backgroundImage: `url(/5.jpeg)`,
        backgroundSize: 'cover',
        backgroundPosition: 'center',
        backgroundRepeat: 'no-repeat',
        width: '100%',
        height: '150vh',
        zIndex: -1,
      }}
    >
      <div
        style={{
          position: 'absolute',
          top: 0,
          left: 0,
          width: '100%',
          height: '150vh',
          backgroundColor: 'rgba(0, 0, 0, 0.5)',
          zIndex: -1,
        }}
      ></div>
      <div style={{ position: 'relative', zIndex: 2, width: '100%' }}>
        <Box height={10} />
        {children}
      </div>
    </div>
  );
}
