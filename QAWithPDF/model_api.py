import os
from dotenv import load_dotenv
import sys

from llama_index.llms.gemini import Gemini
import google.generativeai as genai
from exception import customexception
from logger import logging

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=GOOGLE_API_KEY)

def load_model():
    """
    Loads the Gemini 2.5 Flash model.
    """
    try:
        # User confirmed 2.5 Flash is working for their key
        model = Gemini(
            model="models/gemini-2.5-flash", 
            api_key=GOOGLE_API_KEY
        )
        return model
    except Exception as e:
        raise customexception(e, sys)