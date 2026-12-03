import time
from datetime import datetime, timedelta, timezone
import firebase_admin
from firebase_admin import credentials, firestore
from google.cloud.firestore_v1.base_query import FieldFilter

class Bridge:
    def __init__(self, key, project):
        self.app = firebase_admin.initialize_app(credentials.Certificate(key), {'projectId': project})
        if self.app.project_id != project:
            raise ValueError('Proyecto incorrecto')
        self.db = firestore.client(self.app)
    def open(self, token):
        self.db.collection('sessions').document(token).create({'expires': datetime.now(timezone.utc)+timedelta(minutes=10)}, timeout=10)
    def read(self, token):
        doc = self.db.collection('submissions').document(token).get(timeout=10)
        return doc.to_dict() if doc.exists else None
    def close(self, token):
        batch=self.db.batch()
        for collection in ('sessions','submissions'):
            batch.delete(self.db.collection(collection).document(token))
        batch.commit(timeout=10)
    def cleanup(self):
        for doc in self.db.collection('sessions').where(filter=FieldFilter('expires','<=',datetime.now(timezone.utc))).limit(100).stream(timeout=10):
            self.close(doc.id)
