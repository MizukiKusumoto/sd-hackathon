'use client';
import { useEffect, useState } from 'react';
import { useRouter } from 'next/navigation';
import { signInWithGoogle, onAuthStateChanged } from '@/lib/firebase/auth.js';
import {
  Box,
  Button,
  Card,
  CardActions,
  CardContent,
  Stack,
  Typography,
} from '@mui/material';
import TravelExploreIcon from '@mui/icons-material/TravelExplore';

export default function SignIn() {
  const router = useRouter();
  const [user, setUser] = useState(null);

  useEffect(() => {
    const unsubscribe = onAuthStateChanged((authUser) => {
      if (authUser) {
        setUser(authUser);
        router.push('/home');
      }
    });

    return () => unsubscribe();
  }, [router]);

  const handleSignIn = async (event) => {
    event.preventDefault();
    await signInWithGoogle();
  };

  return (
    <Stack
      className='profile'
      sx={{
        justifyContent: 'center',
        alignItems: 'center',
        width: '100%',
        height: '50vh',
      }}
    >
      {!user ? (
        <Stack direction='row' sx={{ width: '100%' }}>
          <Box sx={{ width: '30%' }}>
            <TravelExploreIcon
              sx={{
                fontSize: 500,
                color: 'rgba(0, 255, 255, 0.5)',
                marginTop: '110%',
                marginLeft: '50%',
              }}
            />
          </Box>
          <Stack
            sx={{ width: '70%', textAlign: 'center' }}
            alignItems='center'
            justifyContent='center'
          >
            <Card
              variant='outlined'
              sx={{
                marginTop: '40%',
                opacity: 0.8,
                width: '60%',
              }}
            >
              <CardContent>
                <Typography
                  gutterBottom
                  sx={{ color: 'text.secondary', fontSize: 30 }}
                  padding={4}
                  paddingBottom={0}
                  paddingTop={0}
                >
                  <b style={{ color: 'black' }}>MosaicLens</b>
                  は、あなたにぴったりの旅行先を提案します。
                </Typography>
                <Typography
                  gutterBottom
                  sx={{ color: 'text.secondary', fontSize: 28 }}
                  padding={4}
                  paddingBottom={0}
                  paddingTop={0}
                >
                  気になる土地を入力すると、
                  <br />
                  近くの観光地を教えます。
                </Typography>
                <Typography
                  gutterBottom
                  sx={{ color: 'text.secondary', fontSize: 30 }}
                  padding={4}
                  paddingBottom={0}
                  paddingTop={0}
                >
                  なんと、周辺の衛星画像を
                  <br />
                  使ったモザイクアートで。
                </Typography>
              </CardContent>
              <CardActions>
                <Button
                  onClick={handleSignIn}
                  sx={{
                    color: 'white',
                    backgroundColor: 'rgba(0, 0, 0, 0.5)',
                    '&:hover': {
                      backgroundColor: 'rgba(0, 0, 0, 0.7)',
                    },
                    width: '300px',
                    height: '50px',
                    fontSize: '30px',
                    textTransform: 'none',
                    border: '1px solid black',
                    margin: 'auto',
                  }}
                >
                  Sign in with Google
                </Button>
              </CardActions>
            </Card>
          </Stack>
        </Stack>
      ) : (
        <p>Redirecting...</p>
      )}
    </Stack>
  );
}
