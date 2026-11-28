"""Bounded multi-shift optimisation. Every assignment remains a recommendation."""
from datetime import timedelta
from typing import Literal
from pydantic import BaseModel, Field, model_validator
from workflows import TimeWindow, RotaCandidate, TimedShiftRequest, timed_replacements

class OpenShift(BaseModel):
    shift_id: str=Field(min_length=1,max_length=80)
    required_qualification: str=Field(min_length=1,max_length=100)
    window: TimeWindow

class RotaPlan(BaseModel):
    fictional_data: Literal[True]
    minimum_rest_hours: float=Field(ge=0,le=48,allow_inf_nan=False)
    max_new_hours_per_staff: float=Field(gt=0,le=168,allow_inf_nan=False)
    shifts: list[OpenShift]=Field(min_length=1,max_length=30)
    candidates: list[RotaCandidate]=Field(min_length=1,max_length=60)

    @model_validator(mode="after")
    def unique(self):
        for ids in ([s.shift_id for s in self.shifts],[c.staff_id for c in self.candidates]):
            if len(set(ids))!=len(ids):
                raise ValueError("Duplicate IDs")
        return self

def optimize_rota(data: RotaPlan):
    from ortools.sat.python import cp_model
    from math import ceil, floor
    model=cp_model.CpModel()
    x={}
    exclusions={}
    duration=[ceil((s.window.end-s.window.start).total_seconds()/60) for s in data.shifts]
    rest=timedelta(hours=data.minimum_rest_hours)
    for i,s in enumerate(data.shifts):
        eligibility=timed_replacements(TimedShiftRequest(fictional_data=True,required_qualification=s.required_qualification,shift=s.window,minimum_rest_hours=data.minimum_rest_hours,candidates=data.candidates))
        allowed={c["staff_id"] for c in eligibility["eligible"]}
        exclusions[s.shift_id]=eligibility["excluded"]
        for j,c in enumerate(data.candidates):
            if c.staff_id in allowed:
                x[i,j]=model.new_bool_var(f"shift_{i}_staff_{j}")
        model.add(sum(x[i,j] for j in range(len(data.candidates)) if (i,j) in x)<=1)
    for j,c in enumerate(data.candidates):
        model.add(sum(duration[i]*x[i,j] for i in range(len(data.shifts)) if (i,j) in x)<=floor(data.max_new_hours_per_staff*60))
        for i,a in enumerate(data.shifts):
            for k in range(i+1,len(data.shifts)):
                if (i,j) not in x or (k,j) not in x:
                    continue
                b=data.shifts[k]
                first,second=sorted([a.window,b.window],key=lambda w:w.start)
                if second.start-first.end<rest:
                    model.add(x[i,j]+x[k,j]<=1)
    # Maximise coverage first, then minimise peak new minutes assigned to one worker.
    max_minutes=model.new_int_var(0,floor(data.max_new_hours_per_staff*60),"peak_new_minutes")
    for j in range(len(data.candidates)):
        model.add(max_minutes>=sum(duration[i]*x[i,j] for i in range(len(data.shifts)) if (i,j) in x))
    model.maximize((floor(data.max_new_hours_per_staff*60)+1)*sum(x.values())-max_minutes)
    solver=cp_model.CpSolver()
    solver.parameters.max_time_in_seconds=5
    solver.parameters.num_search_workers=1
    status=solver.solve(model)
    if status not in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        return {"solver_status":solver.status_name(status),"assignments":[],"uncovered":[s.shift_id for s in data.shifts],
                "exclusions":exclusions,"status":"pending_duty_manager_review","warning":"No feasible solution returned; do not assign anyone."}
    assignments=[{"shift_id":data.shifts[i].shift_id,"staff_id":data.candidates[j].staff_id} for (i,j),var in x.items() if solver.value(var)]
    covered={a["shift_id"] for a in assignments}
    return {"solver_status":solver.status_name(status),"assignments":assignments,"uncovered":[s.shift_id for s in data.shifts if s.shift_id not in covered],
            "exclusions":exclusions,"status":"pending_duty_manager_review",
            "warning":"Fictional rota proposal only. Maximum hours constrain new assignments, not total work; verify all hospital policies before any action."}
