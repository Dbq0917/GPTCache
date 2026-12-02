import os
import pickle
import struct
import tempfile
import threading
import zlib
from abc import abstractmethod, ABCMeta
from typing import List, Any, Optional, Union

import cachetools
import numpy as np
import requests

from gptcache.manager.eviction import EvictionBase
from gptcache.manager.eviction.distributed_cache import NoOpEviction
from gptcache.manager.eviction_manager import EvictionManager
from gptcache.manager.object_data.base import ObjectBase
from gptcache.manager.scalar_data.base import (
    CacheStorage,
    CacheData,
    DataType,
    Answer,
    Question,
)
from gptcache.manager.vector_data.base import VectorBase, VectorData
from gptcache.utils.error import CacheError, ParamError
from gptcache.utils.log import gptcache_log


class DataManager(metaclass=ABCMeta):
    """DataManager manage the cache data, including save and search"""

    @abstractmethod
    def save(self, question, answer, embedding_data, **kwargs):
        pass

    @abstractmethod
    def import_data(
            self,
            questions: List[Any],
            answers: List[Any],
            embedding_datas: List[Any],
            session_ids: List[Optional[str]],
    ):
        pass

    @abstractmethod
    def get_scalar_data(self, res_data, **kwargs) -> CacheData:
        pass

    def hit_cache_callback(self, res_data, **kwargs):
        pass

    @abstractmethod
    def search(self, embedding_data, **kwargs):
        """search the data in the cache store accrodding to the embedding data

        :return: a list of search result, [[score, id], [score, id], ...]
        """
        pass

    def flush(self):
        pass

    @abstractmethod
    def add_session(self, res_data, session_id, pre_embedding_data):
        pass

    @abstractmethod
    def list_sessions(self, session_id, key):
        pass

    @abstractmethod
    def delete_session(self, session_id):
        pass

    def report_cache(
        self,
        user_question,
        cache_question,
        cache_question_id,
        cache_answer,
        similarity_value,
        cache_delta_time,
    ):
        pass

    @abstractmethod
    def close(self):
        pass


class MapDataManager(DataManager):
    """MapDataManager, store all data in a map data structure.

    New entries are appended to a journal next to ``data_path`` and synced before
    ``save`` returns. The journal is replayed on startup, and records are folded
    into an atomic ``data_path`` snapshot periodically. An incomplete journal
    tail is discarded. Existing pickle snapshots can still be loaded directly.

    :param data_path: the path to save the map data, defaults to 'data_map.txt'.
    :type data_path:  str
    :param max_size: the max size for the cache, defaults to 1000.
    :type max_size: int
    :param get_data_container: a Callable to get the data container, defaults to None.
    :type get_data_container:  Callable
    :param snapshot_threshold: number of journal records between snapshots, defaults to 1000.
    :type snapshot_threshold: int


    Example:
        .. code-block:: python

            from gptcache.manager import get_data_manager

            data_manager = get_data_manager("data_map.txt", 1000)
    """

    JOURNAL_SUFFIX = ".log"
    DEFAULT_SNAPSHOT_THRESHOLD = 1000
    _RECORD_MAGIC = b"GPC1"
    _RECORD_HEADER = struct.Struct(">4sI")
    _RECORD_CHECKSUM = struct.Struct(">I")
    _MAX_RECORD_SIZE = 256 * 1024 * 1024
    _OP_PUT = "put"
    _OP_DELETE = "delete"

    def __init__(
        self,
        data_path,
        max_size,
        get_data_container=None,
        snapshot_threshold=None,
        **kwargs,
    ):
        if get_data_container is None:
            self.data = cachetools.LRUCache(max_size)
        else:
            self.data = get_data_container(max_size)
        self.data_path = data_path
        if snapshot_threshold is None:
            snapshot_threshold = kwargs.pop(
                "snapshot_interval",
                kwargs.pop("snapshot_every", self.DEFAULT_SNAPSHOT_THRESHOLD),
            )
        self._snapshot_threshold = max(1, int(snapshot_threshold))
        data_path = os.fspath(data_path)
        journal_suffix = (
            self.JOURNAL_SUFFIX
            if isinstance(data_path, str)
            else self.JOURNAL_SUFFIX.encode()
        )
        self._journal_path = data_path + journal_suffix
        self._journal_file = None
        self._pending_records = 0
        self._lock = threading.RLock()
        self.init()

    @property
    def snapshot_path(self):
        """Path of the full snapshot file."""
        return self.data_path

    @property
    def journal_path(self):
        """Path of the append-only journal."""
        return self._journal_path

    @property
    def log_path(self):
        """Alias of :attr:`journal_path`."""
        return self._journal_path

    @property
    def append_path(self):
        """Alias of :attr:`journal_path`."""
        return self._journal_path

    @property
    def wal_path(self):
        """Alias of :attr:`journal_path`."""
        return self._journal_path

    @property
    def snapshot_threshold(self):
        return self._snapshot_threshold

    @snapshot_threshold.setter
    def snapshot_threshold(self, value):
        self._snapshot_threshold = max(1, int(value))

    @property
    def snapshot_interval(self):
        return self._snapshot_threshold

    @snapshot_interval.setter
    def snapshot_interval(self, value):
        self._snapshot_threshold = max(1, int(value))

    @property
    def pending(self):
        """Number of journal records waiting for the next snapshot."""
        return self._pending_records

    def init(self):
        self._pending_records = 0
        try:
            with open(self.data_path, "rb") as f:
                self.data = pickle.load(f)
        except FileNotFoundError:
            pass
        except PermissionError:
            raise CacheError(  # pylint: disable=W0707
                f"You don't have permission to access this file <{self.data_path}>."
            )
        except Exception as e:  # pylint: disable=W0703
            gptcache_log.warning(
                "Failed to load the cache snapshot %s, starting with an empty cache: %s",
                self.data_path,
                e,
            )
        self._pending_records = self._load_journal()

    def _load_journal(self):
        valid_end = 0
        record_count = 0
        try:
            journal = open(self._journal_path, "rb")
        except FileNotFoundError:
            return 0
        except PermissionError as e:
            raise CacheError(  # pylint: disable=W0707
                f"You don't have permission to access this file <{self._journal_path}>."
            ) from e

        with journal:
            while True:
                record_start = journal.tell()
                header = journal.read(self._RECORD_HEADER.size)
                if not header:
                    valid_end = record_start
                    break
                if len(header) != self._RECORD_HEADER.size:
                    break

                magic, payload_size = self._RECORD_HEADER.unpack(header)
                if magic != self._RECORD_MAGIC or payload_size > self._MAX_RECORD_SIZE:
                    break

                payload = journal.read(payload_size)
                if len(payload) != payload_size:
                    break
                checksum_data = journal.read(self._RECORD_CHECKSUM.size)
                if len(checksum_data) != self._RECORD_CHECKSUM.size:
                    break
                (checksum,) = self._RECORD_CHECKSUM.unpack(checksum_data)
                if checksum != zlib.crc32(payload) & 0xFFFFFFFF:
                    break

                try:
                    op, key, value = pickle.loads(payload)
                except Exception:  # pylint: disable=W0703
                    break
                if op == self._OP_PUT:
                    self.data[key] = value
                elif op == self._OP_DELETE:
                    self.data.pop(key, None)
                else:
                    break

                valid_end = journal.tell()
                record_count += 1

        try:
            journal_size = os.path.getsize(self._journal_path)
        except OSError:
            journal_size = valid_end
        if valid_end < journal_size:
            gptcache_log.warning(
                "Discarding an incomplete cache journal tail in %s (%d bytes).",
                self._journal_path,
                journal_size - valid_end,
            )
            try:
                os.truncate(self._journal_path, valid_end)
            except OSError as e:
                gptcache_log.warning(
                    "Failed to truncate the incomplete cache journal %s: %s",
                    self._journal_path,
                    e,
                )
        return record_count

    def _encode_record(self, op, key, value):
        payload = pickle.dumps((op, key, value), protocol=pickle.HIGHEST_PROTOCOL)
        return (
            self._RECORD_HEADER.pack(self._RECORD_MAGIC, len(payload))
            + payload
            + self._RECORD_CHECKSUM.pack(zlib.crc32(payload) & 0xFFFFFFFF)
        )

    @staticmethod
    def _write_all(file_obj, data):
        remaining = memoryview(data)
        while remaining:
            written = file_obj.write(remaining)
            if not written:
                raise OSError("Failed to write to the cache journal")
            remaining = remaining[written:]

    def _open_journal(self):
        if self._journal_file is None or self._journal_file.closed:
            directory = os.path.dirname(os.path.abspath(self._journal_path))
            os.makedirs(directory, exist_ok=True)
            journal_exists = os.path.exists(self._journal_path)
            self._journal_file = open(self._journal_path, "ab", buffering=0)
            if not journal_exists:
                self._fsync_directory(directory)
        return self._journal_file

    def _sync_journal(self):
        if self._journal_file is not None and not self._journal_file.closed:
            self._journal_file.flush()
            os.fsync(self._journal_file.fileno())

    def _close_journal(self):
        if self._journal_file is not None:
            try:
                self._sync_journal()
            finally:
                self._journal_file.close()
                self._journal_file = None

    def _append_records(self, records):
        if not records:
            return
        with self._lock:
            journal = self._open_journal()
            for op, key, value in records:
                self._write_all(journal, self._encode_record(op, key, value))
            journal.flush()
            os.fsync(journal.fileno())
            self._pending_records += len(records)
            if self._pending_records >= self._snapshot_threshold:
                self.snapshot()

    @staticmethod
    def _fsync_directory(directory):
        try:
            directory_fd = os.open(directory, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def snapshot(self):
        """Atomically write the current map and clear the replay journal."""
        with self._lock:
            directory = os.path.dirname(os.path.abspath(self.data_path))
            os.makedirs(directory, exist_ok=True)
            temp_fd, temp_path = tempfile.mkstemp(
                prefix=os.path.basename(self.data_path) + ".",
                suffix=".tmp",
                dir=directory,
            )
            try:
                with os.fdopen(temp_fd, "wb") as f:
                    pickle.dump(self.data, f, protocol=pickle.HIGHEST_PROTOCOL)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(temp_path, self.data_path)
                self._fsync_directory(directory)
            except Exception:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
                raise

            self._close_journal()
            try:
                os.truncate(self._journal_path, 0)
            except FileNotFoundError:
                pass
            self._pending_records = 0

    def save(self, question, answer, embedding_data, **kwargs):
        if isinstance(question, Question):
            question = question.content
        session = kwargs.get("session", None)
        session_id = {session.name} if session else set()
        value = (question, answer, embedding_data, session_id)
        with self._lock:
            self.data[embedding_data] = value
            self._append_records([(self._OP_PUT, embedding_data, value)])

    def import_data(
        self,
        questions: List[Any],
        answers: List[Any],
        embedding_datas: List[Any],
        session_ids: List[Optional[str]],
    ):
        if (
            len(questions) != len(answers)
            or len(questions) != len(embedding_datas)
            or len(questions) != len(session_ids)
        ):
            raise ParamError("Make sure that all parameters have the same length")
        records = []
        with self._lock:
            for i, embedding_data in enumerate(embedding_datas):
                value = (
                    questions[i],
                    answers[i],
                    embedding_datas[i],
                    {session_ids[i]} if session_ids[i] else set(),
                )
                self.data[embedding_data] = value
                records.append((self._OP_PUT, embedding_data, value))
            self._append_records(records)

    def get_scalar_data(self, res_data, **kwargs) -> CacheData:
        session = kwargs.get("session", None)
        if session:
            answer = (
                res_data[1].answer if isinstance(res_data[1], Answer) else res_data[1]
            )
            if not session.check_hit_func(
                session.name, list(res_data[3]), [res_data[0]], answer
            ):
                return None
        return CacheData(question=res_data[0], answers=res_data[1])

    def search(self, embedding_data, **kwargs):
        try:
            return [self.data[embedding_data]]
        except KeyError:
            return []

    def flush(self):
        try:
            with self._lock:
                self._sync_journal()
                if (
                    self._pending_records >= self._snapshot_threshold
                    or not os.path.exists(self.data_path)
                ):
                    self.snapshot()
        except PermissionError:
            gptcache_log.error(
                "You don't have permission to access the cache files for %s.",
                self.data_path,
            )

    def add_session(self, res_data, session_id, pre_embedding_data):
        with self._lock:
            res_data[3].add(session_id)
            key = res_data[2]
            self._append_records([(self._OP_PUT, key, res_data)])

    def list_sessions(self, session_id=None, key=None):
        session_ids = set()
        for k in self.data:
            if session_id and session_id in self.data[k][3]:
                session_ids.add(k)
            elif len(self.data[k][3]) > 0:
                session_ids.update(self.data[k][3])
        return list(session_ids)

    def delete_session(self, session_id):
        with self._lock:
            keys = self.list_sessions(session_id=session_id)
            records = []
            for k in keys:
                self.data[k][3].remove(session_id)
                if len(self.data[k][3]) == 0:
                    del self.data[k]
                    records.append((self._OP_DELETE, k, None))
                else:
                    records.append((self._OP_PUT, k, self.data[k]))
            self._append_records(records)

    def close(self):
        with self._lock:
            try:
                self._sync_journal()
            finally:
                self._close_journal()


def normalize(vec):
    magnitude = np.linalg.norm(vec)
    normalized_v = vec / magnitude
    return normalized_v


class SSDataManager(DataManager):
    """Generate SSDataManage to manager the data.

    :param s: CacheStorage to manager the scalar data, it can be generated with :meth:`gptcache.manager.CacheBase`.
    :type s: CacheStorage
    :param v: VectorBase to manager the vector data, it can be generated with :meth:`gptcache.manager.VectorBase`.
    :type v:  VectorBase
    :param o: ObjectBase to manager the object data, it can be generated with :meth:`gptcache.manager.ObjectBase`.
    :type o:  ObjectBase
    :param e: EvictionBase to manager the eviction data, it can be generated with :meth:`gptcache.manager.EvictionBase`.
    :type e:  EvictionBase
    """

    def __init__(
        self,
        s: CacheStorage,
        v: VectorBase,
        o: Optional[ObjectBase],
        e: Optional[EvictionBase],
        max_size,
        clean_size,
        policy="LRU"
    ):
        self.s = s
        self.v = v
        self.o = o
        self.eviction_manager = EvictionManager(self.s, self.v)
        if e is None:
            e = EvictionBase(name="memory",
                             maxsize=max_size,
                             clean_size=clean_size,
                             policy=policy,
                             on_evict=self._clear)
        self.eviction_base = e

        if not isinstance(self.eviction_base, NoOpEviction):
            # if eviction manager is no op redis, we don't need to put data into eviction base
            self.eviction_base.put(self.s.get_ids(deleted=False))

    def _clear(self, marked_keys):
        self.eviction_manager.soft_evict(marked_keys)
        if self.eviction_manager.check_evict():
            self.eviction_manager.delete()

    def save(self, question, answer, embedding_data, **kwargs):
        """Save the data and vectors to cache and vector storage.

        :param question: question data.
        :type question: str
        :param answer: answer data.
        :type answer: str, Answer or (Any, DataType)
        :param embedding_data: vector data.
        :type embedding_data: np.ndarray

        Example:
            .. code-block:: python

                import numpy as np
                from gptcache.manager import get_data_manager, CacheBase, VectorBase

                data_manager = get_data_manager(CacheBase('sqlite'), VectorBase('faiss', dimension=128))
                data_manager.save('hello', 'hi', np.random.random((128, )).astype('float32'))
        """
        session = kwargs.get("session", None)
        session_id = session.name if session else None
        self.import_data([question], [answer], [embedding_data], [session_id])

    def _process_answer_data(self, answers: Union[Answer, List[Answer]]):
        if isinstance(answers, Answer):
            answers = [answers]
        new_ans = []
        for ans in answers:
            if ans.answer_type != DataType.STR:
                new_ans.append(Answer(self.o.put(ans.answer), ans.answer_type))
            else:
                new_ans.append(ans)
        return new_ans

    def _process_question_data(self, question: Union[str, Question]):
        if isinstance(question, Question):
            if question.deps is None:
                return question

            for dep in question.deps:
                if dep.dep_type == DataType.IMAGE_URL:
                    dep.dep_type.data = self.o.put(requests.get(dep.data).content)
            return question

        return Question(question)

    def import_data(
        self,
        questions: List[Any],
        answers: List[Answer],
        embedding_datas: List[Any],
        session_ids: List[Optional[str]],
    ):
        if (
            len(questions) != len(answers)
            or len(questions) != len(embedding_datas)
            or len(questions) != len(session_ids)
        ):
            raise ParamError("Make sure that all parameters have the same length")
        cache_datas = []
        embedding_datas = [
            normalize(embedding_data) for embedding_data in embedding_datas
        ]
        for i, embedding_data in enumerate(embedding_datas):
            if self.o is not None and not isinstance(answers[i], str):
                ans = self._process_answer_data(answers[i])
            else:
                ans = answers[i]

            cache_datas.append(
                CacheData(
                    question=self._process_question_data(questions[i]),
                    answers=ans,
                    embedding_data=embedding_data.astype("float32"),
                    session_id=session_ids[i],
                )
            )
        ids = self.s.batch_insert(cache_datas)
        self.v.mul_add(
            [
                VectorData(id=ids[i], data=embedding_data)
                for i, embedding_data in enumerate(embedding_datas)
            ]
        )
        self.eviction_base.put(ids)

    def get_scalar_data(self, res_data, **kwargs) -> Optional[CacheData]:
        session = kwargs.get("session", None)
        cache_data = self.s.get_data_by_id(res_data[1])
        if cache_data is None:
            return None

        if session:
            cache_answer = (
                cache_data.answers[0].answer
                if isinstance(cache_data.answers[0], Answer)
                else cache_data.answers[0]
            )
            res_list = self.list_sessions(key=res_data[1])
            cache_session_ids, cache_questions = [r.session_id for r in res_list], [
                r.session_question for r in res_list
            ]
            if not session.check_hit_func(
                session.name, cache_session_ids, cache_questions, cache_answer
            ):
                return None

        for ans in cache_data.answers:
            if ans.answer_type != DataType.STR:
                ans.answer = self.o.get(ans.answer)
        return cache_data

    def hit_cache_callback(self, res_data, **kwargs):
        self.eviction_base.get(res_data[1])

    def search(self, embedding_data, **kwargs):
        embedding_data = normalize(embedding_data)
        top_k = kwargs.get("top_k", -1)
        return self.v.search(data=embedding_data, top_k=top_k)

    def flush(self):
        self.s.flush()
        self.v.flush()

    def add_session(self, res_data, session_id, pre_embedding_data):
        self.s.add_session(res_data[1], session_id, pre_embedding_data)

    def list_sessions(self, session_id=None, key=None):
        res = self.s.list_sessions(session_id, key)
        if key:
            return res
        if session_id:
            return list(r.id for r in res)
        return list(set(r.session_id for r in res))

    def delete_session(self, session_id):
        keys = self.list_sessions(session_id=session_id)
        self.s.delete_session(keys)

    def report_cache(
        self,
        user_question,
        cache_question,
        cache_question_id,
        cache_answer,
        similarity_value,
        cache_delta_time,
    ):
        self.s.report_cache(
            user_question,
            cache_question,
            cache_question_id,
            cache_answer,
            similarity_value,
            cache_delta_time,
        )

    def close(self):
        self.s.close()
        self.v.close()
