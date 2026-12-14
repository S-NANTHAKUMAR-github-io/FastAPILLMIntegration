from pydantic import BaseModel
from typing import List, Optional


class BlogTitles(BaseModel):
    titles: List[str]


class BlogPostGeneratorResponse(BaseModel):
    success: bool
    message: str
    titles: List[str]


# NEW: Add these models
class BlogTitleWithDescription(BaseModel):
    title: str
    description: str

class BlogTitlesWithDescriptions(BaseModel):
    titles_with_descriptions: List[BlogTitleWithDescription]