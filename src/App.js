import React, { useState } from "react";

const App = () => {
  const [file, setFile] = useState(null);
  const [emotion, setEmotion] = useState("");
  const [loading, setLoading] = useState(false);

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile && selectedFile.type.startsWith("audio/")) {
      setFile(selectedFile);
    } else {
      alert("Please upload a valid audio file!");
      setFile(null);
    }
  };

  const handleUpload = async () => {
    if (!file) {
      alert("Please select an audio file first!");
      return;
    }

    setLoading(true);
    setEmotion("");

    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch("/predict", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || `Request failed with ${res.status}`);
      }

      const data = await res.json();
      setEmotion(data.emotion || "Unknown");
    } catch (e) {
      console.error(e);
      alert(e.message || "Prediction failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex flex-col items-center justify-center bg-gray-950 text-white px-4">
      <h1 className="text-4xl font-bold mb-8">🎧 Emotion Detection</h1>

      <div className="bg-gray-900 p-8 rounded-2xl shadow-lg text-center w-full max-w-md">
        <input
          type="file"
          accept="audio/*"
          onChange={handleFileChange}
          className="mb-4 block w-full text-sm text-gray-300 file:mr-4 file:py-2 file:px-4 
                     file:rounded-full file:border-0 file:text-sm file:font-semibold 
                     file:bg-indigo-600 file:text-white hover:file:bg-indigo-500"
        />

        <button
          onClick={handleUpload}
          disabled={loading}
          className={`px-6 py-2 rounded-lg font-semibold transition ${
            loading
              ? "bg-gray-600 cursor-not-allowed"
              : "bg-indigo-600 hover:bg-indigo-500"
          }`}
        >
          {loading ? "Analyzing..." : "Detect Emotion"}
        </button>

        {emotion && (
          <div className="mt-6 p-4 bg-gray-800 rounded-lg">
            <h2 className="text-2xl font-semibold">Detected Emotion:</h2>
            <p className="text-3xl font-bold text-indigo-400 mt-2">{emotion}</p>
          </div>
        )}
      </div>
    </div>
  );
};

export default App;
