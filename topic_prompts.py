"""Bilingual descriptions for zero-shot nearest-prototype classification."""
import numpy as np
from embed_titles import PRIVATE, encode

PROMPTS = {
    "Football": ["Football goals, soccer highlights and league matches", "Futbol maç özeti goller ve transfer haberleri", "FIFA soccer, Ronaldo and Messi", "Galatasaray Fenerbahçe Beşiktaş futbol"],
    "Basketball": ["NBA basketball highlights and dunks", "Basketbol maçı smaç ve üçlükler", "Basketball players and game highlights", "NBA oyuncuları ve basketbol antrenmanı"],
    "Chess": ["Chess puzzle, checkmate and tactics", "Satranç açılışları ve mat taktikleri", "Grandmaster chess tournament", "Satranç oyunu ve hamleler"],
    "Gaming": ["Video games, esports and gameplay", "Bilgisayar oyunları ve yayıncılar", "Valorant Minecraft CS GO League of Legends gaming clips", "Oyun yayını ve komik oyun anları"],
    "Fitness": ["Gym workout and bodybuilding", "Kas geliştirme fitness ve antrenman", "Strength training and exercise routine", "Spor salonu egzersizleri ve beslenme"],
    "Other sports": ["Running, swimming, racing and athletics", "Dövüş sporları boks ve güreş", "UFC boxing martial arts and sports highlights", "Voleybol tenis ve diğer sporlar"],
    "Technology": ["Programming tutorials, Python code and artificial intelligence", "Yazılım bilgisayar ve programlama", "Smartphone reviews, technology and electronic gadgets", "Telefon inceleme teknoloji ve donanım"],
    "Education": ["Science, mathematics and engineering explained", "Üniversite dersleri sınav ve YKS", "Study tips, language lessons and exam preparation", "Bilim matematik fizik ve eğitim"],
    "Current affairs": ["Politics, current events and news", "Türkiye gündemi siyaset ve son dakika haberleri", "Economics, law and public policy", "Ekonomi hukuk ve seçimler"],
    "History": ["History documentaries and geography", "Tarih savaşlar ve Osmanlı", "World history and ancient civilizations", "Coğrafya ülkeler ve dünya tarihi"],
    "Music": ["Songs, rap, concert and live performance", "Türkçe müzik ve şarkılar", "Music video, guitar and singing", "Konser klip ve rap"],
    "Film and TV": ["Movies, TV series and actors", "Film ve dizi sahneleri", "Cinema, anime and movie trailers", "Sinema oyuncular ve fragman"],
    "Comedy": ["Stand up comedy, jokes and funny moments", "Komik anlar mizah ve şakalar", "Comedy sketches, memes and reactions", "Stand up komedi ve eğlence"],
    "Food": ["Cooking recipes and street food", "Yemek tarifleri ve mutfak", "Baking and restaurant reviews", "Lezzet tatlı ve sokak yemekleri"],
    "Lifestyle": ["Everyday life, travel and personal vlogs", "Günlük hayat gezi ve vlog", "Friends, relationships and personal stories", "İlişkiler arkadaşlar aile ve anılar"],
    "Vehicles": ["Cars, motorcycles and driving", "Araba ve motosiklet inceleme", "Automotive engines and car reviews", "Otomobil motor ve sürüş"],
}


if __name__ == "__main__":
    texts = [s for group in PROMPTS.values() for s in group]
    embeddings = encode(texts).reshape(len(PROMPTS), 4, -1)
    centers = embeddings.mean(axis=1)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    np.savez(PRIVATE / "prototypes.npz", centers=centers, prompts=texts)
