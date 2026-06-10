from pymongo import MongoClient
import re
from rapidfuzz import fuzz
import os

MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("MONGO_DB_NAME", "musiccrs")

def connect_db():
    client = MongoClient(MONGO_URI)
    return client[DB_NAME]
def fetch_db():
    db = connect_db()
    return db
