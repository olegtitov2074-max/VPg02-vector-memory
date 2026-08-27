"""
Модуль клиента Pinecone для работы с векторной базой данных.

Предоставляет класс PineconeClient с методами для подключения,
записи, чтения, поиска и удаления векторов.
"""

import os
from typing import Optional, Any
from pinecone import Pinecone, ServerlessSpec


class PineconeClient:
    """
    Клиент для работы с векторной базой данных Pinecone.

    Поддерживает подключение, запись, поиск, чтение и удаление векторов.
    Использует новый Pinecone API (pinecone >= 3.0).

    Examples:
        >>> pc = PineconeClient(index_name="my-index", dimension=1536)
        >>> pc.connect()
        >>> pc.upsert(vectors=[{"id": "1", "values": [0.1, 0.2, ...]}])
        >>> results = pc.query(vector=[0.1, 0.2, ...], top_k=5)
        >>> pc.delete(ids=["1"])
        >>> pc.delete_all()
    """

    def __init__(self, index_name: str, dimension: int = 1536):
        """
        Инициализация клиента Pinecone.

        Args:
            index_name: Имя индекса Pinecone для работы с векторами.
            dimension: Размерность векторов (должна совпадать с размерностью
                эмбеддингов, по умолчанию 1536 для text-embedding-3-small).
        """
        self.index_name = index_name
        self.dimension = dimension
        self._pc: Optional[Pinecone] = None
        self._index = None

    def connect(self) -> None:
        """
        Подключается к Pinecone и инициализирует указатель на индекс.

        Создаёт индекс, если его не существует, используя serverless
        спецификацию с метрикой cosine.

        Raises:
            ValueError: Если PINECONE_API_KEY не задан в .env.
            Exception: При ошибке подключения к Pinecone.
        """
        api_key = os.getenv("PINECONE_API_KEY")

        if not api_key:
            raise ValueError(
                "Не задан PINECONE_API_KEY в .env файле."
            )

        # Инициализируем клиент Pinecone
        self._pc = Pinecone(api_key=api_key)

        # Получаем список всех индексов
        indexes = self._pc.list_indexes()
        index_names = [idx.name for idx in indexes]

        # Создаём индекс, если его не существует
        if self.index_name not in index_names:
            self._pc.create_index(
                name=self.index_name,
                dimension=self.dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            print(f"Индекс '{self.index_name}' создан.")
        else:
            print(f"Индекс '{self.index_name}' найден.")

        self._index = self._pc.Index(self.index_name)
        print(f"Подключено к индексу '{self.index_name}'.")

    @property
    def index(self):
        """
        Указатель на текущий индекс Pinecone.

        Returns:
            Указатель на индекс Pinecone.

        Raises:
            RuntimeError: Если не выполнено подключение (нужно вызвать connect()).
        """
        if self._index is None:
            raise RuntimeError(
                "Клиент не подключён. Вызовите метод connect() перед использованием."
            )
        return self._index

    def upsert(
        self,
        vectors: list[dict],
        namespace: Optional[str] = None,
        batch_size: int = 100,
    ) -> dict:
        """
        Записывает (или обновляет) векторы в индекс Pinecone.

        Args:
            vectors: Список словарей, каждый содержит:
                - id (str): уникальный идентификатор вектора;
                - values (list[float]): векторное представление;
                - metadata (dict, опционально): дополнительные данные.
            namespace: Имя пространства имён (опционально).
            batch_size: Размер батча для пакетной вставки (по умолчанию 100).

        Returns:
            Словарь с результатами операции upsert от Pinecone.
        """
        result = self.index.upsert(
            vectors=vectors,
            namespace=namespace,
            batch_size=batch_size,
        )
        return result

    def query(
        self,
        vector: list[float],
        top_k: int = 5,
        namespace: Optional[str] = None,
        include_metadata: bool = True,
        include_values: bool = False,
    ) -> dict:
        """
        Выполняет поиск наиболее похожих векторов.

        Args:
            vector: Запрос-вектор для поиска.
            top_k: Количество ближайших соседей (по умолчанию 5).
            namespace: Пространство имён для поиска (опционально).
            include_metadata: Включать метаданные в результат (по умолчанию True).
            include_values: Включать значения векторов в результат (по умолчанию False).

        Returns:
            Словарь с результатами поиска от Pinecone:
                - matches: список найденных векторов с id, score, metadata;
                - namespace: пространство имён;
                - total_matches: общее количество совпадений.
        """
        result = self.index.query(
            vector=vector,
            top_k=top_k,
            namespace=namespace,
            include_metadata=include_metadata,
            include_values=include_values,
        )
        return result

    def fetch(self, ids: list[str], namespace: Optional[str] = None) -> dict:
        """
        Читает векторы по списку идентификаторов.

        Args:
            ids: Список идентификаторов векторов для чтения.
            namespace: Пространство имён (опционально).

        Returns:
            Словарь с запрошенными векторами и их метаданными.
        """
        result = self.index.fetch(ids=ids, namespace=namespace)
        return result

    def delete(
        self,
        ids: Optional[list[str]] = None,
        namespace: Optional[str] = None,
        delete_all: bool = False,
    ) -> None:
        """
        Удаляет векторы из индекса.

        Args:
            ids: Список идентификаторов для удаления.
            namespace: Пространство имён (опционально).
            delete_all: Если True — удаляет все векторы в пространстве имён.

        Raises:
            ValueError: Если не заданы ни ids, ни delete_all=True.
        """
        if not ids and not delete_all:
            raise ValueError(
                "Укажите ids для удаления или установите delete_all=True."
            )

        self.index.delete(
            ids=ids,
            namespace=namespace,
            delete_all=delete_all,
        )

    def delete_all(self, namespace: Optional[str] = None) -> None:
        """
        Удаляет все векторы из индекса или из указанного пространства имён.

        Args:
            namespace: Пространство имён. Если None — удаляются все векторы.
        """
        self.index.delete(delete_all=True, namespace=namespace)

    def describe_index_stats(self) -> dict:
        """
        Возвращает статистику индекса (количество векторов и др.).

        Returns:
            Словарь со статистикой индекса.
        """
        result = self.index.describe_index_stats()
        return result

    def close(self) -> None:
        """Закрывает соединение с Pinecone."""
        self._index = None
        self._pc = None
