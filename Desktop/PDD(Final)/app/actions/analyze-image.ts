"use server"

import { GoogleGenAI, Type } from "@google/genai"
import type { DetectionResult } from "@/PDD/types"

const responseSchema = {
  type: Type.OBJECT,
  properties: {
    plant_type: {
      type: Type.STRING,
      description: 'The type of plant identified in the image (e.g., "Tomato", "Rose").',
    },
    disease_name: {
      type: Type.STRING,
      description: 'The common name of the disease identified. If the plant is healthy, this should be "Healthy".',
    },
    confidence_score: {
      type: Type.NUMBER,
      description: "A score from 0 to 100 representing the model's confidence in its diagnosis.",
    },
    description: {
      type: Type.STRING,
      description: "A detailed paragraph describing the disease, its symptoms, and its effects on the plant.",
    },
    treatments: {
      type: Type.OBJECT,
      properties: {
        organic: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: "A list of organic treatment options or steps.",
        },
        chemical: {
          type: Type.ARRAY,
          items: { type: Type.STRING },
          description: "A list of chemical treatment options or steps.",
        },
      },
    },
    preventive_care: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: "A list of steps and advice for preventing this disease in the future.",
    },
  },
  required: ["plant_type", "disease_name", "confidence_score", "description", "treatments", "preventive_care"],
}

export async function analyzeImage(base64ImageData: string, mimeType: string): Promise<DetectionResult> {
  const API_KEY = process.env.GEMINI_API_KEY

  if (!API_KEY) {
    throw new Error("GEMINI_API_KEY environment variable is not set. Please add it to a local `.env.local` file or set it in your deployment environment variables.")
  }

  const ai = new GoogleGenAI({ apiKey: API_KEY })

  const imagePart = {
    inlineData: {
      data: base64ImageData,
      mimeType,
    },
  }

  const textPart = {
    text: `You are an expert plant pathologist. Analyze this image of a plant leaf. 
    Identify the plant type and any diseases present. If the plant appears healthy, state "Healthy" as the disease name and provide general care tips. 
    Provide a confidence score for your diagnosis. 
    Give a detailed description of the disease.
    Finally, provide distinct lists for organic treatments, chemical treatments, and preventive care measures.
    Return the response in the specified JSON format.`,
  }

  try {
    const response = await ai.models.generateContent({
      model: "gemini-2.5-flash",
      contents: { parts: [imagePart, textPart] },
      config: {
        responseMimeType: "application/json",
        responseSchema: responseSchema,
        temperature: 0.2,
      },
    })

    const jsonString = response.text.trim()
    const result = JSON.parse(jsonString)
    return result as DetectionResult
  } catch (error) {
    console.error("Error calling Gemini API:", error)
    throw new Error("Failed to get a valid response from the AI model.")
  }
}
