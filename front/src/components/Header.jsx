'use client';
import { Box, Stack } from '@mui/material';
import Sidebar from './Sidebar';

export default function Header({ initialUser }) {
  return (
    <header
      style={{
        backgroundColor: 'rgba(255, 255, 255, 0.9)',
        padding: '5px 10px',
      }}
    >
      <Stack direction='row' spacing={2} justifyContent='space-between'>
        <Box fontSize={30}>MosaicLens</Box>
        <Sidebar initialUser={initialUser} />
      </Stack>
    </header>
  );
}
