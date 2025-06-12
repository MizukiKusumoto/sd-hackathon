'use client';

import {
  Backdrop,
  Box,
  Button,
  CircularProgress,
  Dialog,
  DialogActions,
  DialogContent,
  DialogContentText,
  IconButton,
  Stack,
  TextField,
} from '@mui/material';
import axios from 'axios';
import { useEffect, useState } from 'react';
import SubdirectoryArrowLeftIcon from '@mui/icons-material/SubdirectoryArrowLeft';
import { Delete, PhotoCamera } from '@mui/icons-material';
import { useOutput } from '@/context/OutputContext';
import { useRouter } from 'next/navigation';

export default function Entry({ page }) {
  const [loading, setLoading] = useState(false);
  const [open, setOpen] = useState(false);
  const [inputImage, setInputImage] = useState(null);
  const [shouldGenerate, setShouldGenerate] = useState(false);
  const [_, setOutput, inputText, setInputText, preview, setPreview] =
    useOutput();
  const router = useRouter();

  const generateMosaic = () => {
    if (!inputImage) return;
    setLoading(true);

    const file = new FormData();
    file.append('title', 'null');
    file.append('image', inputImage);

    axios
      .post(process.env.MOSAIC_API_URL, file, {
        headers: { 'Content-Type': 'multipart/form-data' },
        responseType: 'blob',
      })
      .then((response) => {
        const imageUrl = URL.createObjectURL(response.data);
        setOutput(imageUrl);
        setLoading(false);
        router.push('/output');
      })
      .catch((error) => {
        console.error('Error uploading file:', error);
        setLoading(false);
        setOpen(true);
      });
  };

  const handleSubmitText = () => {
    if (!inputText) return;
    setLoading(true);

    axios
      .post(
        process.env.AI_API_URL,
        { prompt: inputText },
        {
          headers: {
            'content-type': 'multipart/form-data',
          },
          responseType: 'blob',
        }
      )
      .then((response) => {
        const blob = new Blob([response.data], {
          type: response.data.type,
        });
        setInputImage(blob);
        setShouldGenerate(true);
      })
      .catch((error) => {
        console.error('Error uploading text:', error);
        setLoading(false);
        setOpen(true);
      });
  };

  const handleImageChange = (event) => {
    const selectedImage = event.target.files[0];
    if (selectedImage) {
      setInputImage(selectedImage);
      setPreview(URL.createObjectURL(selectedImage));
    }
  };

  const handleDelete = () => {
    setInputImage(null);
    setPreview(null);
    const input = document.getElementById('file-input');
    if (input) {
      input.value = ''; // Clear the input value
    }
  };

  useEffect(() => {
    if (inputImage && shouldGenerate) {
      generateMosaic();
      setShouldGenerate(false);
    }
  }, [inputImage, shouldGenerate]);

  return (
    <Stack
      height={600}
      direction='column'
      spacing={1}
      alignItems='center'
      justifyContent='center'
    >
      <Backdrop
        sx={(theme) => ({ color: '#fff', zIndex: theme.zIndex.drawer + 1 })}
        open={loading}
      >
        <CircularProgress color='inherit' />
      </Backdrop>
      <Dialog
        open={open}
        onClose={() => setOpen(false)}
        aria-describedby='alert-dialog-description'
      >
        <DialogContent>
          <DialogContentText id='alert-dialog-description'>
            生成に失敗しました。もう一度お試しください。
          </DialogContentText>
        </DialogContent>
        <DialogActions>
          <Button onClick={() => setOpen(false)} autoFocus>
            OK
          </Button>
        </DialogActions>
      </Dialog>
      <Box height={10} />
      {page === 'home' ? (
        <Stack direction='row' width='80%'>
          <TextField
            id='entry'
            placeholder='気になる目的地を入力してください'
            variant='outlined'
            onChange={(event) => setInputText(event.target.value)}
            autoComplete='off'
            sx={{
              backgroundColor: 'white',
              borderRadius: 100,
              '& fieldset': {
                border: 'none',
              },
              width: '100%',
            }}
            slotProps={{
              input: {
                endAdornment: (
                  <IconButton
                    onClick={handleSubmitText}
                    sx={{
                      color: 'black',
                      backgroundColor: 'white',
                      ':hover': { backgroundColor: 'whitesmoke' },
                    }}
                  >
                    <SubdirectoryArrowLeftIcon />
                  </IconButton>
                ),
              },
            }}
          />
        </Stack>
      ) : (
        <Box
          sx={{
            display: 'flex',
            flexDirection: 'column',
            alignItems: 'center',
            gap: 2,
            paddingTop: '100px',
          }}
        >
          {preview && (
            <Box
              sx={{
                position: 'relative',
                width: 300,
                height: 300,
                border: '1px solid #ccc',
              }}
            >
              <img
                src={preview}
                alt='Preview'
                style={{ width: '100%', height: '100%', objectFit: 'cover' }}
              />
              <IconButton
                aria-label='delete'
                sx={{
                  position: 'absolute',
                  top: 8,
                  right: 8,
                  color: 'black',
                  backgroundColor: 'white',
                  ':hover': { backgroundColor: 'gray' },
                }}
                onClick={handleDelete}
              >
                <Delete />
              </IconButton>
            </Box>
          )}
          <Stack direction='row' spacing={3}>
            <Box>
              <input
                accept='image/*'
                style={{ display: 'none' }}
                id='file-input'
                type='file'
                onChange={handleImageChange}
              />
              <label htmlFor='file-input'>
                <Button
                  variant='contained'
                  component='span'
                  startIcon={<PhotoCamera />}
                  sx={{
                    fontSize: '20px',
                    backgroundColor: inputImage ? 'red' : 'primary.main',
                  }}
                >
                  {inputImage ? '画像を変更' : '画像を選択'}
                </Button>
              </label>
            </Box>
            {inputImage && (
              <Button
                variant='contained'
                color='primary'
                onClick={() => setShouldGenerate(true)}
                sx={{ fontSize: '20px' }}
              >
                Submit
              </Button>
            )}
          </Stack>
        </Box>
      )}
    </Stack>
  );
}
