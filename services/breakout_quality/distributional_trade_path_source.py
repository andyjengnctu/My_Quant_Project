"""Exact-money consumer of canonical, signed censored-path observations.

Reuses the observer, Teacher and raw accounting artifacts, not a Positive DL.
The original ordered-risk proof is independently reconstructed before use.
"""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd

from core.censored_likelihood import GEOMETRIC_COMPETING_RISKS
from services.breakout_quality.censored_trade_path_source import CensoredTradePathSource, RiskPhase
from services.breakout_quality.formal_mintrade40_pit_source import slice_formal_mintrade40_pit_source_for_fold


class ExactMoneyRiskSource:
    def __init__(self, *, capability, project_root, frames, group_table, teacher,
                 exchange_calendar, profile, input_inventory):
        self.capability, self.profile = capability, profile
        self.root, self.groups = Path(project_root), group_table
        self.legacy = CensoredTradePathSource(capability=GEOMETRIC_COMPETING_RISKS,
            project_root=project_root, frames=frames, group_table=group_table, teacher=teacher,
            exchange_calendar=exchange_calendar, profile=capability.source_profile, input_inventory=input_inventory)
        self.phases = {}

    def __deepcopy__(self, memo):
        return self

    def phase(self, exclusive_cutoff):
        boundary = pd.Timestamp(exclusive_cutoff).normalize()
        key = str(boundary.date())
        if key in self.phases:
            return self.phases[key]
        cutoff = self.legacy.calendar[self.legacy.calendar < boundary][-1]
        _, teacher_digest = slice_formal_mintrade40_pit_source_for_fold(self.legacy.teacher, fit_cutoff=cutoff)
        directory = self.root / 'outputs/filters/breakout_quality/censored_phase_evidence' / self.capability.source_profile / f'seed_{self.legacy.teacher.seed}'
        matches = []
        for path in directory.glob(f'asof_{cutoff:%Y%m%d}_*.json'):
            index = json.loads(path.read_text(encoding='utf-8'))
            proof = index.get('phase_evidence', {})
            if (index.get('schema') == 'canonical_censored_phase_observations.v1'
                and index.get('profile') == self.capability.source_profile
                and index.get('input_inventory') == self.legacy.input_inventory
                and index.get('source_teacher_sha256') == self.legacy.teacher.param_sha256
                and proof.get('teacher_asof_sha256') == teacher_digest
                and proof.get('exclusive_cutoff') == key):
                matches.append((path,index))
        if len(matches) > 1:
            raise ValueError('Ambiguous canonical risk-source indexes; no arbitrary provenance selection')
        if not matches:
            # This delegates missing-source work to the original canonical observer.
            self.legacy.phase(boundary)
            return self._after_build(boundary)
        path, index = matches[0]
        n = len(self.groups)
        target = np.full((n,2),np.nan,dtype=np.float32)
        raw = np.full(n,np.nan,dtype=np.float64)
        dates = np.full(n,np.datetime64('NaT'),dtype='datetime64[D]')
        fills = dates.copy()
        origins = np.full(n,'',dtype=object)
        reasons = np.full(n,'outside_phase_or_no_executable_session',dtype=object)
        groups = {str(t): rows for t,rows in self.groups.groupby('ticker',sort=False,observed=True)}
        for artifact in index['artifacts']:
            source_path = (self.root / artifact['path']).resolve()
            if not source_path.is_relative_to(self.root.resolve()):
                raise ValueError('Risk artifact escapes project root')
            if sha256(source_path.read_bytes()).hexdigest() != artifact['sha256']:
                raise ValueError('Canonical risk observation artifact SHA mismatch')
            with np.load(source_path,allow_pickle=False) as record:
                if str(record['identity']) != source_path.stem:
                    raise ValueError('Risk source identity differs from pinned artifact')
                rows = groups[str(artifact['ticker'])]
                positions = rows['source_pos'].to_numpy(dtype=np.int64)
                lookup = {int(p):i for i,p in enumerate(record['position'])}
                applicable = np.array([int(p) in lookup for p in positions])
                ids = rows.index.to_numpy(dtype=np.int64)[applicable]
                take = np.array([lookup[int(p)] for p in positions[applicable]],dtype=np.int64)
                observed_info = record['information_date'][take].astype('datetime64[D]')
                expected_info = pd.to_datetime(self.groups.iloc[ids]['date']).to_numpy(dtype='datetime64[D]')
                if not np.array_equal(observed_info,expected_info) or np.any(observed_info >= np.datetime64(key)):
                    raise ValueError('Risk information-date alignment/PIT violation')
                target[ids,0],target[ids,1] = record['cause'][take],record['duration'][take]
                raw[ids] = record['net_pnl'][take]
                dates[ids],fills[ids] = record['boundary'][take],record['fill'][take]
                origins[ids],reasons[ids] = record['origin'][take],record['reason'][take]
        valid = np.isfinite(target).all(axis=1)
        natural = valid & (target[:,0] >= 0)
        censor = valid & ~natural
        if (np.isfinite(raw[~natural]).any() or not np.isfinite(raw[natural]).all()
            or np.any(dates[valid] >= np.datetime64(key)) or np.any(fills[valid] > dates[valid])
            or np.any(target[valid,1] < 1)):
            raise ValueError('Illegal natural/censored observation or PIT boundary')
        milli = np.rint(raw[natural]*1000)
        if np.any(np.abs(raw[natural]*1000-milli) > 1e-5) or np.any(np.abs(milli) >= 2**53):
            raise ValueError('Canonical NetPnL is not exactly recoverable integer milli-TWD')
        # Preserve the old f32 proof bytes solely to verify that historical source.
        evidence = {k:v for k,v in index['phase_evidence'].items() if not k.startswith('selected_') and k != 'ordered_risk_sha256'}
        self.legacy.phases[key] = RiskPhase(target,raw.astype(np.float32),dates,fills,origins,reasons,evidence)
        legal = self.legacy.legal_ids(exclusive_cutoff=boundary)
        reconstructed = self.legacy.proof(legal,exclusive_cutoff=boundary)
        if reconstructed != index['phase_evidence']:
            raise ValueError('Reconstructed canonical risk proof differs from frozen producer')
        joint = np.full((n,3),np.nan,dtype=np.float64)
        joint[:,:2] = target
        joint[natural,2] = milli
        result = RiskPhase(joint,raw,dates,fills,origins,reasons,
            {**reconstructed,'exact_money_source_index':str(path.relative_to(self.root)),
             'exact_money_source_index_sha256':sha256(path.read_bytes()).hexdigest(),
             'exact_milli_sha256':sha256(milli.astype('<i8').tobytes()).hexdigest(),
             'distribution_contract':self.capability.contract()})
        self.phases[key] = result
        print(f'[Exact money risk] REUSE verified as-of {cutoff.date()} | natural={natural.sum()} censor={censor.sum()}',flush=True)
        return result

    def _after_build(self,boundary):
        # Original producer just published the authoritative index; consume it.
        self.legacy.phases.pop(str(boundary.date()),None)
        return self.phase(boundary)

    def legal_ids(self,*,exclusive_cutoff,start=None):
        self.phase(exclusive_cutoff)
        return self.legacy.legal_ids(exclusive_cutoff=exclusive_cutoff,start=start)

    def proof(self,ids,*,exclusive_cutoff):
        records = self.phase(exclusive_cutoff)
        proof = self.legacy.proof(ids,exclusive_cutoff=exclusive_cutoff)
        return {**proof,'exact_money_source_index_sha256':records.evidence['exact_money_source_index_sha256'],
                'ordered_joint_observation_sha256':sha256(records.targets[np.asarray(ids,dtype=np.int64)].astype('<f8').tobytes()).hexdigest(),
                'distribution_contract':self.capability.contract()}

    def supervision(self,*,source_ids,consumer_ids,cutoff,phase,target_id,target_contract):
        from filters.breakout_quality.phase_supervision import PhaseSupervision
        from filters.breakout_quality.continuous_ranker_data import build_same_date_percentile_targets
        records = self.phase(cutoff)
        ids, consumers = np.asarray(source_ids,dtype=np.int64),np.asarray(consumer_ids,dtype=np.int64)
        self.proof(ids,exclusive_cutoff=cutoff)
        if len(np.unique(ids)) != len(ids) or not np.isin(consumers,ids).all():
            raise ValueError('Illegal exact-money phase membership')
        mask = np.zeros(len(self.groups),dtype=bool); mask[ids]=True
        raw = np.where(mask,records.raw,np.nan)
        percentile = build_same_date_percentile_targets(raw,np.isfinite(raw),self.groups['date'])
        target = np.where(mask[:,None],records.targets,np.nan)
        return PhaseSupervision(phase,target_id,target_contract,pd.Timestamp(cutoff),ids,consumers,mask,raw,percentile,training_target=target)
