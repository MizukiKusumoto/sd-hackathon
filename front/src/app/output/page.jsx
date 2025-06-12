'use client';
import { useOutput } from '@/context/OutputContext';
import {
  Box,
  Button,
  Card,
  CardActions,
  CardContent,
  Stack,
  Typography,
} from '@mui/material';
import { useRouter } from 'next/navigation';

export default function Output() {
  const [output, setOutput, inputText, setInputText, preview, setPreview] =
    useOutput();
  const router = useRouter();
  return (
    <Stack direction='row' spacing={1} alignItems='center' marginTop='100px'>
      <Stack
        sx={{ width: '40%', textAlign: 'center' }}
        alignItems='center'
        justifyContent='center'
      >
        <Card
          variant='outlined'
          sx={{
            opacity: 0.8,
            marginLeft: '10%',
            width: '80%',
          }}
        >
          <CardContent>
            <Typography
              gutterBottom
              sx={{ color: 'text.secondary', fontSize: 30 }}
            >
              入力：
            </Typography>
            {inputText && (
              <Typography
                gutterBottom
                sx={{ color: 'text.secondary', fontSize: 28 }}
              >
                {inputText}
              </Typography>
            )}
            {preview && (
              <img
                src={preview}
                alt='入力'
                style={{ width: '300px', height: '300px', objectFit: 'cover' }}
              />
            )}
          </CardContent>
          <CardActions>
            <Stack direction='row' spacing={2} width='100%'>
              <Box width='50%'>
                <Button
                  href={output}
                  download='output.png'
                  sx={{
                    color: 'white',
                    backgroundColor: 'rgba(0, 0, 255, 0.5)',
                    '&:hover': {
                      backgroundColor: 'rgba(0, 0, 255, 0.7)',
                    },
                    width: '150px',
                    height: '50px',
                    fontSize: '30px',
                    textTransform: 'none',
                    border: '1px solid black',
                  }}
                >
                  保存
                </Button>
              </Box>
              <Box width='50%'>
                <Button
                  onClick={() => {
                    router.push('/home');
                    setInputText('');
                    setPreview(null);
                    setOutput(null);
                  }}
                  sx={{
                    color: 'white',
                    backgroundColor: 'rgba(255, 0, 0, 0.5)',
                    '&:hover': {
                      backgroundColor: 'rgba(255, 0, 0, 0.7)',
                    },
                    width: '150px',
                    height: '50px',
                    fontSize: '30px',
                    textTransform: 'none',
                    border: '1px solid black',
                  }}
                >
                  戻る
                </Button>
              </Box>
            </Stack>
          </CardActions>
        </Card>
      </Stack>
      <Stack sx={{ width: '60%' }} alignItems='center' justifyContent='center'>
        {output && (
          <img
            src={output}
            alt='出力'
            style={{ width: '65%', height: '65%', objectFit: 'cover' }}
          />
        )}
      </Stack>
    </Stack>
  );
}
