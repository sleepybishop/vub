#!/usr/bin/env python3
import sys
import socket
import argparse
import os
import math
import re

# Try importing msgpack. If not available, we can fallback to the text protocol
try:
    import msgpack
    HAS_MSGPACK = True
except ImportError:
    HAS_MSGPACK = False

# Try importing sentence_transformers for high-quality dense vector embeddings
try:
    from sentence_transformers import SentenceTransformer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


class SimpleTFIDFEmbedder:
    """
    A lightweight TF-IDF / Hashing embedder that converts text into unit vectors 
    without requiring external deep learning libraries.
    """
    def __init__(self, dimension=128):
        self.dimension = dimension

    def embed(self, text):
        # Tokenize and clean text
        words = re.findall(r'\b\w+\b', text.lower())
        vector = [0.0] * self.dimension
        if not words:
            return vector

        # Compute simple bag-of-words using djb2 hashing
        for word in words:
            # djb2 hash
            h = 5381
            for char in word:
                h = ((h << 5) + h) + ord(char)
                h &= 0xFFFFFFFF
            index = h % self.dimension
            vector[index] += 1.0

        # L2 Normalize the vector
        sq_sum = sum(v * v for v in vector)
        if sq_sum > 0.0:
            norm = math.sqrt(sq_sum)
            vector = [v / norm for v in vector]
        
        return vector


class VUBClient:
    def __init__(self, host="127.0.0.1", port=8000, dimension=128):
        self.host = host
        self.port = port
        self.dimension = dimension
        
        # Initialize embedders
        if HAS_TRANSFORMERS:
            print("INFO: Loaded SentenceTransformer ('all-MiniLM-L6-v2') for neural embeddings.")
            # Note: MiniLM-L6-v2 has 384 dimensions. If the database is 128, we can project it 
            # or print a warning. For simplicity, we fallback to TF-IDF if dimensions don't match 
            # or project it. Let's use TF-IDF by default or MiniLM if dimension matches 384.
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
        else:
            self.model = None
            
        self.tfidf_embedder = SimpleTFIDFEmbedder(dimension)

    def get_vector(self, text):
        if self.model and self.dimension == 384:
            # Generate MiniLM embeddings (384 dimensions)
            emb = self.model.encode(text).tolist()
            # Normalize just in case
            norm = math.sqrt(sum(v*v for v in emb))
            return [v/norm for v in emb] if norm > 0 else emb
        else:
            # Fallback to local TF-IDF hashing vectorizer
            return self.tfidf_embedder.embed(text)

    def _send_text(self, cmd_str):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            s.connect((self.host, self.port))
            s.sendall(cmd_str.encode('utf-8') + b'\n')
            response = b""
            try:
                while True:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    response += chunk
            except socket.timeout:
                pass
            return response.decode('utf-8')

    def _send_msgpack(self, payload):
        if not HAS_MSGPACK:
            raise RuntimeError("msgpack library is required for MsgPack protocol. Run: pip install msgpack")
        
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.connect((self.host, self.port))
            s.sendall(msgpack.packb(payload))
            
            unpacker = msgpack.Unpacker()
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                unpacker.feed(chunk)
                for msg in unpacker:
                    return msg
            raise RuntimeError("Connection closed without response")

    def status(self):
        try:
            if HAS_MSGPACK:
                return self._send_msgpack({"cmd": "status"})
            else:
                return self._send_text("status")
        except Exception as e:
            return f"Error: {e}"

    def insert(self, doc_id, text, metadata=None):
        vector = self.get_vector(text)
        if HAS_MSGPACK:
            payload = {
                "cmd": "insert",
                "id": doc_id,
                "vector": vector
            }
            if metadata is not None:
                payload["metadata"] = metadata
            return self._send_msgpack(payload)
        else:
            # Use text protocol fallback
            vec_str = ",".join(map(str, vector))
            return self._send_text(f"insert {doc_id} {vec_str}")

    def delete(self, doc_id):
        if HAS_MSGPACK:
            return self._send_msgpack({"cmd": "delete", "id": doc_id})
        else:
            return self._send_text(f"delete {doc_id}")

    def insert_fingerprint(self, doc_id, events):
        if HAS_MSGPACK:
            payload = {
                "cmd": "insert",
                "id": doc_id,
                "events": events
            }
            return self._send_msgpack(payload)
        else:
            raise RuntimeError("msgpack library is required for fingerprint operations.")

    def query_fingerprint(self, events, time_bin_width=0.05, top_k=5):
        if HAS_MSGPACK:
            payload = {
                "cmd": "query",
                "events": events,
                "time_bin_width": time_bin_width,
                "top_k": top_k
            }
            return self._send_msgpack(payload)
        else:
            raise RuntimeError("msgpack library is required for fingerprint operations.")

    def query(self, text, top_k=5, filter_tag=None, recent_first=False, early_term_threshold=0.0,
              strategy=None, min_matching_slices=None, pool_factor=None, start_time=None, end_time=None):
        vector = self.get_vector(text)
        if HAS_MSGPACK:
            payload = {
                "cmd": "query",
                "vector": vector,
                "top_k": top_k
            }
            if filter_tag:
                payload["filter_tag"] = filter_tag
            if strategy:
                payload["strategy"] = strategy
                if min_matching_slices is not None:
                    payload["min_matching_slices"] = min_matching_slices
                if pool_factor is not None:
                    payload["pool_factor"] = pool_factor
                if start_time is not None:
                    payload["start_time"] = start_time
                if end_time is not None:
                    payload["end_time"] = end_time
            elif recent_first:
                payload["recent_first"] = True
                if early_term_threshold > 0.0:
                    payload["early_term_threshold"] = early_term_threshold
            return self._send_msgpack(payload)
        else:
            vec_str = ",".join(map(str, vector))
            return self._send_text(f"query {vec_str} {top_k}")

    def append_segment(self, doc_id, text, tag=None, boost=1.0):
        vector = self.get_vector(text)
        if HAS_MSGPACK:
            segment = {
                "vector": vector,
                "tag": tag if tag else "",
                "boost": boost,
                "start_time": 0.0, "end_time": 0.0,
                "start_offset": 0, "end_offset": len(text),
                "start_line": 1, "start_col": 1, "end_line": 1, "end_col": len(text) + 1
            }
            payload = {
                "cmd": "append",
                "id": doc_id,
                "segment": segment
            }
            return self._send_msgpack(payload)
        else:
            raise RuntimeError("msgpack library is required for append operations.")

    def save(self):
        if HAS_MSGPACK:
            return self._send_msgpack({"cmd": "save"})
        else:
            return self._send_text("save")

    def analyze_scoring_range(self, low_idx, high_idx):
        if HAS_MSGPACK:
            payload = {
                "cmd": "analyze_scoring_range",
                "low_idx": low_idx,
                "high_idx": high_idx
            }
            return self._send_msgpack(payload)
        else:
            return self._send_text(f"analyze_scoring_range {low_idx} {high_idx}")

    def get_tags_common_prefix(self):
        if HAS_MSGPACK:
            return self._send_msgpack({"cmd": "get_tags_common_prefix"})
        else:
            return self._send_text("get_tags_common_prefix")

    def query_max_subarray(self, low_idx, high_idx):
        if HAS_MSGPACK:
            payload = {
                "cmd": "query_max_subarray",
                "low_idx": low_idx,
                "high_idx": high_idx
            }
            return self._send_msgpack(payload)
        else:
            return self._send_text(f"query_max_subarray {low_idx} {high_idx}")

    def get_tags_sequence_hash(self):
        if HAS_MSGPACK:
            return self._send_msgpack({"cmd": "get_tags_sequence_hash"})
        else:
            return self._send_text("get_tags_sequence_hash")

    def get_popular_tags(self, max_k=10):
        if HAS_MSGPACK:
            return self._send_msgpack({"cmd": "get_popular_tags", "max_k": max_k})
        else:
            return self._send_text(f"get_popular_tags {max_k}")

    def shutdown(self):
        if HAS_MSGPACK:
            return self._send_msgpack({"cmd": "shutdown"})
        else:
            return self._send_text("shutdown")


def main():
    parser = argparse.ArgumentParser(description="Python client and vector generator for vub")
    parser.add_argument("--host", default="127.0.0.1", help="vub server host")
    parser.add_argument("--port", type=int, default=8000, help="vub server port")
    parser.add_argument("--dim", type=int, default=128, help="vector dimension (default 128)")
    
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Status command
    subparsers.add_parser("status", help="Get server status")

    # Insert command
    ins_parser = subparsers.add_parser("insert", help="Index a document")
    ins_parser.add_argument("id", help="Document ID")
    ins_parser.add_argument("text", help="Document text content")

    # Delete command
    del_parser = subparsers.add_parser("delete", help="Delete a document")
    del_parser.add_argument("id", help="Document ID")

    # Query command
    q_parser = subparsers.add_parser("query", help="Search documents by text similarity")
    q_parser.add_argument("text", help="Query text")
    q_parser.add_argument("--top-k", type=int, default=5, help="Number of results to return")

    # Index Directory command
    dir_parser = subparsers.add_parser("index-dir", help="Index all text files in a directory")
    dir_parser.add_argument("directory", help="Path to directory containing text files")

    # Save command
    subparsers.add_parser("save", help="Persist database to storage file")
    
    # Shutdown command
    subparsers.add_parser("shutdown", help="Shutdown database server")

    # Analyze Scoring Range command
    asr_parser = subparsers.add_parser("analyze-scoring-range", help="Analyze segment scores in a range")
    asr_parser.add_argument("low_idx", type=int, help="Low segment index")
    asr_parser.add_argument("high_idx", type=int, help="High segment index")

    # Get Tags Common Prefix command
    subparsers.add_parser("get-tags-common-prefix", help="Get longest common prefix of tags")

    # Query Max Subarray command
    qms_parser = subparsers.add_parser("query-max-subarray", help="Get max contiguous subarray sum of segment weights")
    qms_parser.add_argument("low_idx", type=int, help="Low segment index")
    qms_parser.add_argument("high_idx", type=int, help="High segment index")

    # Get Tags Sequence Hash command
    subparsers.add_parser("get-tags-sequence-hash", help="Get sequence rolling hash of database tags")

    # Get Popular Tags command
    gpt_parser = subparsers.add_parser("get-popular-tags", help="Get sliding top popular queried tags")
    gpt_parser.add_argument("--max-k", type=int, default=10, help="Max number of popular tags to return")

    args = parser.parse_args()

    client = VUBClient(host=args.host, port=args.port, dimension=args.dim)

    if args.command == "status":
        print(client.status())
    elif args.command == "insert":
        print(client.insert(args.id, args.text))
    elif args.command == "delete":
        print(client.delete(args.id))
    elif args.command == "query":
        print(client.query(args.text, args.top_k))
    elif args.command == "analyze-scoring-range":
        print(client.analyze_scoring_range(args.low_idx, args.high_idx))
    elif args.command == "get-tags-common-prefix":
        print(client.get_tags_common_prefix())
    elif args.command == "query-max-subarray":
        print(client.query_max_subarray(args.low_idx, args.high_idx))
    elif args.command == "get-tags-sequence-hash":
        print(client.get_tags_sequence_hash())
    elif args.command == "get-popular-tags":
        print(client.get_popular_tags(args.max_k))
    elif args.command == "save":
        print(client.save())
    elif args.command == "shutdown":
        print(client.shutdown())
    elif args.command == "index-dir":
        if not os.path.isdir(args.directory):
            print(f"Error: {args.directory} is not a directory.")
            sys.exit(1)
        
        files = [f for f in os.listdir(args.directory) if f.endswith(".txt")]
        if not files:
            print("No .txt files found in directory.")
            sys.exit(0)
            
        print(f"Indexing {len(files)} text files...")
        for filename in files:
            filepath = os.path.join(args.directory, filename)
            try:
                with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                doc_id = filename
                res = client.insert(doc_id, content)
                print(f"Indexed {doc_id}: {res}")
            except Exception as e:
                print(f"Failed to index {filename}: {e}")


if __name__ == "__main__":
    main()
