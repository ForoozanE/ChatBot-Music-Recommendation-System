"""Simple TF-IDF based command selection helper."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

selection_examples = [
    "add all songs",
    "add the first two",
    "add everything except the one by Metallica",
    "don't add any songs",
    "skip the third song",
    "add all tracks",
    "add only the song by Adele",
    "add just the first one",
    "add none of them",
    "select a few songs",
    "leave out the one by Coldplay",
    "add every track except the last",
    "include only the top three",
    "add number 1",
    "choose track two",
]

non_selection_examples = [
    "play music",
    "pause",
    "stop",
    "who is Adele",
    "what's the weather",
    "play something relaxing",
    "shuffle my playlist",
    "volume up",
    "next song",
    "remove song",
    "view all songs",
    "clear all",
]

vectorizer = TfidfVectorizer().fit(selection_examples + non_selection_examples)
selection_vecs = vectorizer.transform(selection_examples)
non_selection_vecs = vectorizer.transform(non_selection_examples)


def is_selection_command(user_input: str, threshold: float = 0.1) -> bool:
    user_vec = vectorizer.transform([user_input])
    sim_selection = cosine_similarity(user_vec, selection_vecs).max()
    sim_non_selection = cosine_similarity(user_vec, non_selection_vecs).max()
    return sim_selection > sim_non_selection and sim_selection >= threshold
