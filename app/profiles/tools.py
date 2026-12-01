"""The chat's profile tools for one signed-in user, over ProfileService."""

from collections.abc import Callable

from app.profiles.service import DenseSearchBackend, ProfileService, profile_brief
from app.schemas.profile import ProfileToolRun


class UserProfileTools:
    """``dense`` is built on first use: a turn that never matches costs no embedding call."""

    def __init__(
        self,
        service: ProfileService,
        user_id: str,
        dense: Callable[[], DenseSearchBackend],
    ) -> None:
        self.service = service
        self.user_id = user_id
        self._dense_factory = dense
        self._dense: DenseSearchBackend | None = None

    def brief(self) -> str | None:
        profile = self.service.get(self.user_id)
        return profile_brief(profile) if profile else None

    def match(self, *, location: str | None, since_days: int | None, limit: int) -> ProfileToolRun:
        if self._dense is None:
            self._dense = self._dense_factory()
        return self.service.match(
            self.user_id, self._dense, location=location, since_days=since_days, limit=limit
        )

    def gaps(self, job_ids: list[int]) -> ProfileToolRun:
        return self.service.gaps(self.user_id, job_ids)

    def update(self, **changes) -> ProfileToolRun:
        return self.service.update(self.user_id, **changes)
