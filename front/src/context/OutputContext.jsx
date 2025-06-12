'use client';
import { createContext, useContext, useState } from 'react';

const OutputContext = createContext(undefined);

export const OutputProvider = ({ children }) => {
  const [output, setOutput] = useState(null);
  const [inputText, setInputText] = useState('');
  const [preview, setPreview] = useState(null);
  return (
    <OutputContext.Provider
      value={[output, setOutput, inputText, setInputText, preview, setPreview]}
    >
      {children}
    </OutputContext.Provider>
  );
};

export const useOutput = () => {
  const context = useContext(OutputContext);
  if (context === undefined)
    throw new Error("Function 'useOutput' must be used in Provider.");
  return context;
};
