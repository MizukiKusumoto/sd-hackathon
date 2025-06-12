'use client';

import {
  Avatar,
  Box,
  Button,
  Drawer,
  List,
  ListItem,
  ListItemButton,
  ListItemText,
  Stack,
} from '@mui/material';
import { signOut } from '@/lib/firebase/auth.js';
import { redirect } from 'next/navigation';
import ViewListIcon from '@mui/icons-material/ViewList';
import { firebaseConfig } from '@/lib/firebase/config';
import { useEffect, useState } from 'react';
import { onAuthStateChanged } from '@/lib/firebase/auth.js';
import { useRouter } from 'next/navigation';
import { useOutput } from '@/context/OutputContext';

function useUserSession(initialUser) {
  const [user, setUser] = useState(initialUser);
  const router = useRouter();

  useEffect(() => {
    if ('serviceWorker' in navigator) {
      const serializedFirebaseConfig = encodeURIComponent(
        JSON.stringify(firebaseConfig)
      );
      const serviceWorkerUrl = `/auth-service-worker.js?firebaseConfig=${serializedFirebaseConfig}`;

      navigator.serviceWorker
        .register(serviceWorkerUrl)
        .then((registration) => console.log('scope is: ', registration.scope));
    }
  }, []);

  useEffect(() => {
    const unsubscribe = onAuthStateChanged((authUser) => {
      setUser(authUser);

      if (!authUser) {
        router.push('/signin');
      }
    });

    return () => unsubscribe();
  }, [router]);

  return user;
}

export default function Sidebar({ initialUser }) {
  const user = useUserSession(initialUser);
  const [open, setOpen] = useState(false);
  const [output, setOutput, inputText, setInputText, preview, setPreview] =
    useOutput();

  const toggleDrawer = (newOpen) => () => {
    setOpen(newOpen);
  };
  const handleSignOut = (event) => {
    event.preventDefault();
    signOut();
    redirect('/signin');
  };
  const items = [
    {
      text: 'Home',
      func: () => redirect('/home'),
    },
    {
      text: 'Another',
      func: () => redirect('/another'),
    },
    {
      text: 'Sign Out',
      func: handleSignOut,
    },
  ];
  return (
    <>
      {user && !output && (
        <>
          <Button onClick={toggleDrawer(true)}>
            <ViewListIcon color='action' />
          </Button>
          <Drawer open={open} onClose={toggleDrawer(false)} anchor='right'>
            <Box
              sx={{ width: 250, padding: '10px' }}
              role='presentation'
              onClick={toggleDrawer(false)}
            >
              <>
                <Stack direction='row'>
                  <Avatar
                    src={user.photoURL || '/profile.svg'}
                    alt={user.email}
                  />
                  <Box
                    fontSize={20}
                    alignContent='center'
                    width={130}
                    textAlign='right'
                    paddingRight={2}
                  >
                    {user.displayName}
                  </Box>
                </Stack>
                <List>
                  {items.map((item, index) => (
                    <ListItem key={item.text} disablePadding>
                      <ListItemButton onClick={item.func}>
                        <ListItemText primary={item.text} />
                      </ListItemButton>
                    </ListItem>
                  ))}
                </List>
              </>
            </Box>
          </Drawer>
        </>
      )}
    </>
  );
}
