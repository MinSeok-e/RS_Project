"""Complete Kaggle submission history using the SDK's continuation token."""
from . import kaggle_project as k

def all_submissions(api):
    from kagglesdk.competitions.types.competition_api_service import ApiListSubmissionsRequest
    rows={};token='';visited=set()
    with api.build_kaggle_client() as client:
        while True:
            request=ApiListSubmissionsRequest();request.competition_name=k.COMPETITION;request.page_size=100;request.page_token=token
            response=client.competitions.competition_api_client.list_submissions(request)
            batch=response.submissions or []
            if any(row.ref in rows for row in batch):raise k.SubmissionError('Repeated submission ID across token pages')
            rows.update((row.ref,row) for row in batch);next_token=response.next_page_token
            if not next_token:return list(rows.values())
            if not batch or next_token in visited:raise k.SubmissionError('Non-advancing submission history token')
            visited.add(next_token);token=next_token
