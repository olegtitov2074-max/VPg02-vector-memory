"""Тестовый файл для работы с эмбеддингами и Pinecone векторной БД."""

import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from pine import PineconeClient
from facts import FACTS, FACTS_COUNT, FACTS_VW_BEETLE, FACTS_NISSAN

# Загружаем переменные из .env (путь относительно расположения этого файла)
load_dotenv(Path(__file__).parent / ".env")

# Инициализируем клиент PROXYAPI
client = OpenAI(
    api_key=os.getenv("PROXYAPI_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
)


def get_embedding(text: str, model: str = "text-embedding-3-small") -> list[float]:
    """
    Получает эмбеддинг для заданного текста через PROXYAPI.

    Args:
        text: Входной текст для конвертации в эмбеддинг.
        model: Модель PROXYAPI для генерации эмбеддинга.

    Returns:
        Список float-значений эмбеддинга.
    """
    response = client.embeddings.create(input=text, model=model)
    return response.data[0].embedding


def upsert_facts(pc: PineconeClient, facts: list[str], category: str, start_id: int) -> None:
    """
    Генерирует эмбеддинги для списка фактов и записывает их в Pinecone.

    Args:
        pc: Клиент Pinecone.
        facts: Список фактов для вставки.
        category: Категория фактов (VW Beetle или Nissan).
        start_id: Начальный ID для векторов.
    """
    vectors = []
    for i, fact in enumerate(facts):
        embedding = get_embedding(fact)
        vectors.append({
            "id": f"{category}_{start_id + i}",
            "values": embedding,
            "metadata": {
                "fact": fact,
                "category": category,
                "index": i,
            }
        })
        print(f"  [{i + 1}/{len(facts)}] Эмбеддинг для факта {start_id + i + 1}")

    pc.upsert(vectors=vectors)


if __name__ == "__main__":
    try:
        # Подключаемся к Pinecone с индексом "vpg02"
        pc = PineconeClient(index_name="vpg02", dimension=1536)
        pc.connect()

        # Цикл: проходим по каждой фразе, создаём эмбеддинг и сохраняем в Pinecone
        print(f"\n--- Вставка {FACTS_COUNT} фактов в индекс 'vpg02' ---")
        for i, fact in enumerate(FACTS):
            # Создаём ID = порядковый номер фразы
            vector_id = str(i)

            # Получаем эмбеддинг через функцию get_embedding
            embedding = get_embedding(fact)

            # Метаданные содержат саму фразу
            metadata = {"fact": fact}

            # Отправляем вектор в Pinecone
            pc.upsert(vectors=[{
                "id": vector_id,
                "values": embedding,
                "metadata": metadata,
            }])
            print(f"  [{i + 1}/{FACTS_COUNT}] ID: {vector_id}")

        # Статистика
        print("\n--- Статистика индекса 'vpg02' ---")
        pc.describe_index_stats()

        # Поиск: "какой автомобиль называют Годзиллой?"
        print("\n--- Поиск: Годзилла ---")
        query = "какой автомобиль Nissan называют Годзиллой"
        query_vec = get_embedding(query)
        results = pc.query(vector=query_vec, top_k=3)
        for match in results.get("matches", []):
            meta = match.get("metadata", {})
            print(f"  ID: {match['id']}, Score: {match['score']:.4f}")
            print(f"  Факт: {meta.get('fact', '')[:100]}...")

        # Поиск: "что такое Beetle Dune?"
        print("\n--- Поиск: Beetle Dune ---")
        query = "что такое Beetle Dune"
        query_vec = get_embedding(query)
        results = pc.query(vector=query_vec, top_k=3)
        for match in results.get("matches", []):
            meta = match.get("metadata", {})
            print(f"  ID: {match['id']}, Score: {match['score']:.4f}")
            print(f"  Факт: {meta.get('fact', '')[:100]}...")

        # Поиск: "электромобили Nissan"
        print("\n--- Поиск: электромобили Nissan ---")
        query = "электромобили Nissan Leaf"
        query_vec = get_embedding(query)
        results = pc.query(vector=query_vec, top_k=3)
        for match in results.get("matches", []):
            meta = match.get("metadata", {})
            print(f"  ID: {match['id']}, Score: {match['score']:.4f}")
            print(f"  Факт: {meta.get('fact', '')[:100]}...")

        # Закрываем соединение
        pc.close()

    except Exception as e:
        print(f"Ошибка: {e}")
