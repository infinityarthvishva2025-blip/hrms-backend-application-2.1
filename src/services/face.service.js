import '@tensorflow/tfjs-node';
import * as faceapi from '@vladmandic/face-api';
import { Canvas, Image, ImageData, loadImage } from 'canvas';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MODELS_PATH = path.join(__dirname, '../../models');

// Patch face-api for Node.js environment
faceapi.env.monkeyPatch({ Canvas, Image, ImageData });

let modelsLoaded = false;

/**
 * Load models into memory (on server start or first use)
 */
export const loadModels = async () => {
    if (modelsLoaded) return;
    try {
        await faceapi.nets.tinyFaceDetector.loadFromDisk(MODELS_PATH);
        await faceapi.nets.faceLandmark68Net.loadFromDisk(MODELS_PATH);
        await faceapi.nets.faceRecognitionNet.loadFromDisk(MODELS_PATH);
        modelsLoaded = true;
        console.log('✅ Face-API Models loaded on server');
    } catch (error) {
        console.error('❌ Error loading Face-API models:', error);
        throw error;
    }
};

/**
 * Extract face descriptor from a base64 image string
 */
export const extractDescriptorFromImage = async (base64Image) => {
    await loadModels();

    try {
        // Clean base64 string
        const base64Data = base64Image.replace(/^data:image\/\w+;base64,/, "");
        const imageBuffer = Buffer.from(base64Data, 'base64');
        
        // Load image using canvas
        const img = await loadImage(imageBuffer);
        
        // Detect face and extract descriptor
        const detection = await faceapi.detectSingleFace(img, new faceapi.TinyFaceDetectorOptions())
            .withFaceLandmarks()
            .withFaceDescriptor();

        if (!detection) {
            return null; // No face detected
        }

        // Return the 128-float array (as a regular array for JSON serialization)
        return Array.from(detection.descriptor);
    } catch (error) {
        console.error('Descriptor extraction error:', error);
        throw error;
    }
};

/**
 * Compute Euclidean distance between two descriptors
 */
export const computeFaceDistance = (descriptor1, descriptor2) => {
    if (!descriptor1 || !descriptor2) return 1.0;
    
    const d1 = new Float32Array(descriptor1);
    const d2 = new Float32Array(descriptor2);
    
    return faceapi.euclideanDistance(d1, d2);
};
