"""
Telegram бот-помощник с памятью в Pinecone.

Бот запоминает данные пользователей, сохраняет их в векторную базу данных
Pinecone и перед каждым ответом получает контекст из похожих воспоминаний.

Использует:
- pyTelegramBotAPI — для работы с Telegram API
- pine.PineconeClient — для работы с Pinecone
- test.get_embedding — для получения эмбеддингов
- openai.OpenAI — для генерации ответов через LLM
"""

import os
import telebot
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# ============================================================================
# Инициализация Telegram-бота и загрузки переменных
# ============================================================================

# Загружаем переменные из .env
load_dotenv(Path(__file__).parent / ".env")

# Инициализируем Telegram-бот
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
if not TELEGRAM_BOT_TOKEN:
    raise ValueError("TELEGRAM_BOT_TOKEN не задан в .env файле!")

bot = telebot.TeleBot(TELEGRAM_BOT_TOKEN)

# ============================================================================
# Ленивая инициализация клиентов (чтобы избежать конфликтов зависимостей)
# ============================================================================

_openai_client = None
_pc_client = None


def _get_openai_client():
    """Ленивая инициализация клиента OpenAI (PROXYAPI)."""
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        _openai_client = OpenAI(
            api_key=os.getenv("PROXYAPI_KEY"),
            base_url=os.getenv("LLM_BASE_URL"),
        )
    return _openai_client


def _get_pc_client():
    """Ленивая инициализация клиента Pinecone."""
    global _pc_client
    if _pc_client is None:
        from pine import PineconeClient
        _pc_client = PineconeClient(index_name="vpg02", dimension=1536)
        _pc_client.connect()
    return _pc_client


def _get_embedding(text: str, model: str = "text-embedding-3-small") -> list[float]:
    """Получает эмбеддинг через get_embedding из test.py."""
    from test import get_embedding as _get_embedding_func
    return _get_embedding_func(text, model)


# ============================================================================
# Класс Memory — работа с памятью бота
# ============================================================================

class Memory:
    """
    Класс для работы с памятью бота в Pinecone.

    Поддерживает сохранение, поиск и управление воспоминаниями.

    Examples:
        >>> memory = Memory()
        >>> memory.save("Мой любимый цвет — синий")
        >>> results = memory.search("какого я цвета люблю?")
        >>> memory.clear()
    """

    def search_vectors(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Ищет top_k наиболее похожих воспоминаний по текстовому запросу.

        Args:
            query: Текстовый запрос для поиска.
            top_k: Количество возвращаемых результатов (по умолчанию 10).

        Returns:
            Список словарей с найденными воспоминаниями:
                - id: идентификатор воспоминания;
                - score: оценка сходства (0..1, чем выше — тем лучше);
                - metadata: метаданные, содержащие текст воспоминания.
        """
        # Получаем эмбеддинг для запроса
        query_vector = _get_embedding(query)

        # Получаем клиент Pinecone
        pc = _get_pc_client()

        # Ищем похожие векторы в Pinecone
        results = pc.query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=True,
        )

        return results.get("matches", [])

    def save(self, text: str, metadata: Optional[dict] = None) -> str:
        """
        Сохраняет воспоминание в Pinecone.

        Args:
            text: Текст воспоминания для сохранения.
            metadata: Дополнительные метаданные (опционально).

        Returns:
            Уникальный идентификатор сохранённого воспоминания.
        """
        # Получаем метаданные по умолчанию
        if metadata is None:
            metadata = {}
        metadata["text"] = text

        # Получаем эмбеддинг
        vector = _get_embedding(text)

        # Получаем клиент Pinecone
        pc = _get_pc_client()

        # Генерируем уникальный ID на основе текущего количества векторов
        stats = pc.describe_index_stats()
        vector_id = str(stats.get("total_vector_count", 0))

        # Сохраняем в Pinecone
        pc.upsert(vectors=[{
            "id": vector_id,
            "values": vector,
            "metadata": metadata,
        }])

        return vector_id

    def clear(self) -> None:
        """Удаляет все воспоминания из Pinecone."""
        pc = _get_pc_client()
        pc.delete(delete_all=True)

    def get_stats(self) -> dict:
        """
        Возвращает статистику памяти.

        Returns:
            Словарь со статистикой индекса Pinecone.
        """
        pc = _get_pc_client()
        return pc.describe_index_stats()


# Создаём экземпляр памяти
memory = Memory()


# ============================================================================
# Генерация ответов с контекстом
# ============================================================================

def generate_answer(user_message: str) -> str:
    """
    Генерирует ответ на сообщение пользователя с учётом контекста.

    Перед отправкой запроса к LLM ищет top-10 похожих воспоминаний
    и добавляет их в контекст.

    Args:
        user_message: Сообщение пользователя.

    Returns:
        Сгенерированный ответ от LLM.
    """
    # Ищем похожие воспоминания
    memories = memory.search_vectors(user_message, top_k=10)

    # Формируем контекст из воспоминаний (топ-5)
    context = ""
    for i, mem in enumerate(memories[:5], 1):  # Берем топ-5
        content = mem.get('metadata', {}).get('text', '')
        score = mem.get('score', 0)
        context += f"{i}. {content} (релевантность: {score:.2f})\n"
    context += "\n"

    # Формируем системный промпт
    system_prompt = (
        "Ты — умный Telegram-бот-помощник с памятью. "
        "У тебя есть доступ к похожим воспоминаниям из прошлого. "
        "Используй их для более персонализированных ответов. "
        "Отвечай кратко, дружелюбно, на русском языке."
    )

    # Формируем пользовательский запрос
    prompt = f"{context}Пользователь: {user_message}"

    # Лениво инициализируем OpenAI клиент
    client = _get_openai_client()

    # Вызываем LLM
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        max_tokens=500,
        temperature=0.7,
    )

    return response.choices[0].message.content


# ============================================================================
# Обработчики Telegram-команд
# ============================================================================

@bot.message_handler(commands=["start"])
def handle_start(message):
    """Обработка команды /start — приветствие."""
    bot.reply_to(
        message,
        "👋 Привет! Я бот с памятью.\n\n"
        "Я умею:\n"
        "• Запоминать данные из ваших сообщений\n"
        "• Искать похожие воспоминания перед ответом\n"
        "• Отвечать с учётом сохранённой информации\n\n"
        "Просто напишите мне что-нибудь — я запомню! 😊"
    )


@bot.message_handler(commands=["help"])
def handle_help(message):
    """Обработка команды /help — справка."""
    bot.reply_to(
        message,
        "📋 Доступные команды:\n\n"
        "/start — начать работу\n"
        "/help — показать справку\n"
        "/save <текст> — сохранить воспоминание вручную\n"
        "/stats — показать статистику памяти\n"
        "/clear — очистить все воспоминания\n"
        "/search <запрос> — поиск по воспоминаниям\n\n"
        "Или просто пишите обычные сообщения — я запомню и отвечу! 🧠"
    )


@bot.message_handler(commands=["save"])
def handle_save(message):
    """Обработка команды /save — сохранение воспоминания."""
    # Извлекаем текст после команды
    parts = message.text.split(" ", 1)
    if len(parts) < 2:
        bot.reply_to(message, "❌ Укажите текст для сохранения.\nПример: /save Мой любимый цвет — синий")
        return

    text = parts[1].strip()
    if not text:
        bot.reply_to(message, "❌ Текст не может быть пустым.")
        return

    # Сохраняем воспоминание
    vector_id = memory.save(text, metadata={"source": "user_save"})
    bot.reply_to(
        message,
        f"✅ Запомнил: «{text}»\nID: {vector_id}"
    )


@bot.message_handler(commands=["stats"])
def handle_stats(message):
    """Обработка команды /stats — статистика памяти."""
    stats = memory.get_stats()
    total = stats.get("total_vector_count", 0)
    bot.reply_to(
        message,
        f"📊 Статистика памяти:\n\n"
        f"Воспоминаний: {total}"
    )


@bot.message_handler(commands=["clear"])
def handle_clear(message):
    """Обработка команды /clear — очистка памяти."""
    memory.clear()
    bot.reply_to(message, "🗑️ Все воспоминания удалены.")


@bot.message_handler(commands=["search"])
def handle_search(message):
    """Обработка команды /search — поиск по воспоминаниям."""
    parts = message.text.split(" ", 1)
    if len(parts) < 2:
        bot.reply_to(message, "❌ Укажите запрос для поиска.\nПример: /search автомобиль")
        return

    query = parts[1].strip()
    results = memory.search_vectors(query, top_k=5)

    if not results:
        bot.reply_to(message, "😔 Ничего не найдено.")
        return

    lines = ["🔍 Найдено воспоминаний:\n"]
    for i, mem in enumerate(results, 1):
        score = mem.get("score", 0)
        meta = mem.get("metadata", {})
        text = meta.get("text", "Без текста")
        lines.append(f"{i}. [{score:.2f}] {text}")

    bot.reply_to(message, "\n".join(lines))


@bot.message_handler(func=lambda message: True)
def handle_all_messages(message):
    """Обработка всех остальных сообщений."""
    # Сохраняем сообщение как воспоминание
    memory.save(message.text, metadata={"source": "chat"})

    # Генерируем и отправляем ответ
    try:
        answer = generate_answer(message.text)
        bot.reply_to(message, answer)
    except Exception as e:
        bot.reply_to(
            message,
            f"⚠️ Ошибка при генерации ответа: {e}"
        )


# ============================================================================
# Запуск бота
# ============================================================================

if __name__ == "__main__":
    # Загружаем факты из facts.py в память бота
    from facts import FACTS
    
    print("🤖 Бот запущен...")
    print("📚 Загрузка фактов в память...")
    
    # Очищаем старую память и загружаем факты
    memory.clear()
    
    saved_count = 0
    for fact in FACTS:
        memory.save(fact, metadata={"source": "facts"})
        saved_count += 1
    
    print(f"✅ Загружено {saved_count} фактов в память бота.")
    print("Нажмите Ctrl+C для остановки.")
    
    bot.infinity_polling()
