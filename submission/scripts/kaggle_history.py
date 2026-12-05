"""Kaggle history using response page tokens, including >=100 submissions."""
from kagglesdk.competitions.types.competition_api_service import ApiListSubmissionsRequest
from . import kaggle_project as legacy

def all_submissions(api):
    rows={};token='';tokens=set()
    with api.build_kaggle_client() as client:
        while True:
            req=ApiListSubmissionsRequest();req.competition_name=legacy.COMPETITION;req.page_size=100;req.page_token=token
            if not token:req.page=1
            response=client.competitions.competition_api_client.list_submissions(req)
            batch=response.submissions or []
            if any(row.ref in rows for row in batch):raise legacy.SubmissionError('Repeated submission ID in token pagination')
            rows.update((row.ref,row) for row in batch);next_token=response.next_page_token
            if not next_token:return list(rows.values())
            if next_token in tokens:raise legacy.SubmissionError('Repeated history page token')
            tokens.add(next_token);token=next_token

def install():
    # Keep old submission source unchanged while fixing its runtime paginator.
    legacy.all_submissions=all_submissions
